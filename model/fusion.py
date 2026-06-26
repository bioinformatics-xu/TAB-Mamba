
import torch
import torch.nn as nn
import torch.nn.functional as F

class SimplifiedStateSpaceModel(nn.Module):
    def __init__(self, input_dim, hidden_dim):
        super(SimplifiedStateSpaceModel, self).__init__()
        self.A = nn.Parameter(torch.randn(hidden_dim, hidden_dim))
        self.B = nn.Parameter(torch.randn(hidden_dim, input_dim))
        self.leaky_relu = nn.LeakyReLU(negative_slope=0.01)
        self.init_parameters()

    def init_parameters(self):
        nn.init.xavier_uniform_(self.A)
        nn.init.xavier_uniform_(self.B)

    def forward(self, x):
        batch_size, seq_len, input_dim = x.size()
        hidden_dim = self.A.size(0)
        hidden_state = torch.randn(batch_size, hidden_dim, device=x.device) * 0.01
        for t in range(seq_len):
            input_t = x[:, t, :]
            hidden_state = self.leaky_relu(torch.matmul(hidden_state, self.A) + torch.matmul(input_t, self.B.t()))
        return hidden_state

class InteractionFusionMamba(nn.Module):
    def __init__(self, input_dim1, input_dim2, input_dim3, hidden_dim):
        super(InteractionFusionMamba, self).__init__()
        self.input_linear = nn.Linear( input_dim1+input_dim2+input_dim3, hidden_dim)

        self.medical_record_ssm = SimplifiedStateSpaceModel(hidden_dim, hidden_dim)
        self.activation = nn.Tanh()
        self.nan_replacement = nn.Parameter(torch.tensor(1e-6))
        self.dropout = nn.Dropout(0.2)  # 添加Dropout

    def forward(self, medical_record_input, gene_data_input, clinical_info_input):
        medical_record_input = torch.nan_to_num(medical_record_input, nan=0.0)
        gene_data_input = torch.nan_to_num(gene_data_input, nan=0.0)
        clinical_info_input = torch.nan_to_num(clinical_info_input, nan=0.0)

        medical_record_input = torch.where(medical_record_input == 0.0, self.nan_replacement, medical_record_input)
        gene_data_input = torch.where(gene_data_input == 0.0, self.nan_replacement, gene_data_input)
        clinical_info_input = torch.where(clinical_info_input == 0.0, self.nan_replacement, clinical_info_input)

        batch_size, seq_len, _ = medical_record_input.size()
        gene_data_input = gene_data_input.unsqueeze(1).expand(batch_size, seq_len, -1)
        clinical_info_input = clinical_info_input.unsqueeze(1).expand(batch_size, seq_len, -1)

        combined_input = torch.cat([medical_record_input, gene_data_input, clinical_info_input], dim=2)


        combined_input = self.input_linear(combined_input)
        combined_input = self.dropout(combined_input)  # 应用Dropout

        output = self.medical_record_ssm(combined_input)
        output = self.activation(output)

        return output