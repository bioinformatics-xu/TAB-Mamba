#---------------------------------
# import torch
# from torch import nn
# import torch.nn.functional as F
# from bi_mamba.bi_mamba import BiMambaWrapper
# from model.fusion import InteractionFusionMamba
# from mamba_ssm import Mamba  # 保留Mamba导入（fusion模块可能仍需要）
#
#
# class MLPDimReduction(nn.Module):
#     """MLP-based dimensionality reduction module.
#
#     使用简单的多层感知机进行降维，替代Mamba降维方式。
#     计算效率更高，但无法捕获序列依赖关系。
#     """
#
#     def __init__(self, in_dim, out_dim, hidden_dim=None, dropout=0.1):
#         """
#         Args:
#             in_dim: 输入特征维度
#             out_dim: 输出特征维度（reduced_dim）
#             hidden_dim: 隐藏层维度，默认为 out_dim * 2
#             dropout: dropout概率
#         """
#         super().__init__()
#         if hidden_dim is None:
#             hidden_dim = out_dim * 2
#
#         self.mlp = nn.Sequential(
#             nn.Linear(in_dim, hidden_dim),
#             nn.ELU(alpha=1.0),
#             nn.Dropout(dropout),
#             nn.Linear(hidden_dim, out_dim)
#         )
#
#     def forward(self, x):
#         # x: [batch, length, in_dim]
#         return self.mlp(x)  # [B, L, out_dim]
#
#
# class SimpleSurvivalModel(nn.Module):
#     def __init__(self,
#                  n_predictors,
#                  n_intervals,
#                  reduced_dim=64,
#                  additional_features_dim=4,
#                  gene_features_dim=326):
#         super(SimpleSurvivalModel, self).__init__()
#
#         # 替换为MLP降维（仅改动这一行）
#         self.input_projection = MLPDimReduction(n_predictors, reduced_dim)
#
#         self.bi_mamba_network = BiMambaWrapper(
#             d_model=reduced_dim,
#             bidirectional=True,
#             bidirectional_strategy="timestepfusion",
#             bidirectional_weight_tie=True
#         )
#
#         # 修复：fusion 输出维度与拼接维度不匹配的问题
#         fusion_out_dim = 32
#         fusion_in_dim = gene_features_dim + additional_features_dim + fusion_out_dim
#         self.linear = nn.Linear(fusion_in_dim, fusion_out_dim)
#
#         self.fusion = InteractionFusionMamba(reduced_dim,
#                                              gene_features_dim,
#                                              additional_features_dim,
#                                              fusion_out_dim)
#
#         self.fc_layers = nn.Sequential(
#             nn.Linear(fusion_out_dim, 128),
#             nn.BatchNorm1d(128),
#             nn.ELU(alpha=1.0),
#             nn.Dropout(0),
#
#             nn.Linear(128, fusion_out_dim),
#             nn.BatchNorm1d(fusion_out_dim),
#             nn.ELU(alpha=1.0),
#             nn.Dropout(0),
#
#
#             nn.Linear(fusion_out_dim, n_intervals)
#         )
#
#     def forward(self, x, lengths, gene_features, additional_features):
#         # 1. MLP降维（替换Mamba降维）
#         x = self.input_projection(x) # [B, L, reduced_dim]
#
#         # 2. 双向 Mamba
#         x = self.bi_mamba_network(x, lengths)  # [B, L, reduced_dim]
#
#         # 3. 处理 NaN/Inf
#         gene_features = torch.nan_to_num(gene_features, nan=0.0, posinf=0.0, neginf=0.0)
#         additional_features = torch.nan_to_num(additional_features, nan=0.0, posinf=0.0, neginf=0.0)
#
#         # 4. 多模态融合
#         fusion_output = self.fusion(x, gene_features, additional_features)  # [B, fusion_out_dim]
#
#         # 5. 拼接 + 线性降维
#         fused = torch.cat([gene_features, additional_features, fusion_output], dim=1)
#         output = self.linear(fused)  # [B, fusion_out_dim]
#
#         # 6. MLP 头
#         x_m = self.fc_layers(output)
#         x_m = torch.clamp(x_m, min=-10.0, max=10.0)
#         x_m = torch.sigmoid(x_m)
#         return x_m

#---------------------------------原始
import torch
from torch import nn
import torch.nn.functional as F
from bi_mamba.bi_mamba import BiMambaWrapper
from model.fusion import InteractionFusionMamba


class SimpleSurvivalModel(nn.Module):
    def __init__(self,
                 n_predictors,
                 n_intervals,
                 reduced_dim=64,
                 additional_features_dim=8,
                 gene_features_dim=326):
        super(SimpleSurvivalModel, self).__init__()

        # 输入降维
        self.input_projection = nn.Linear(n_predictors, reduced_dim)

        # 双向 Mamba
        self.bi_mamba_network = BiMambaWrapper(
            d_model=reduced_dim,
            bidirectional=True,
            bidirectional_strategy="timestepfusion",
            bidirectional_weight_tie=True
        )

        # 3. 拼接 + 线性降维  → 32 维
        # 拼接后维度：reduced_dim + gene_features_dim + additional_features_dim
        fusion_in_dim = gene_features_dim + additional_features_dim + 32
        self.linear = nn.Linear(fusion_in_dim, 32)

        # 多模态融合 → 输出 32 维
        self.fusion = InteractionFusionMamba(reduced_dim,
                                             gene_features_dim,
                                             additional_features_dim,
                                             32)

        # 3 层 MLP：32 → 64 → 32 → n_intervals
        self.fc_layers = nn.Sequential(
            nn.Linear(32, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.1),

            nn.Linear(32, n_intervals)
        )

    def forward(self, x, lengths, gene_features, additional_features):
        # 1. 降维
        x = torch.relu(self.input_projection(x))  # [B, L, reduced_dim]

        # 2. 双向 Mamba
        x = self.bi_mamba_network(x, lengths)  # [B, L, reduced_dim]
        # x = x.mean(dim=1)  # -> [B, reduced_dim]

        # 3. 把 NaN/Inf 填 0
        gene_features = torch.nan_to_num(gene_features, nan=0.0, posinf=0.0, neginf=0.0)
        additional_features = torch.nan_to_num(additional_features, nan=0.0, posinf=0.0, neginf=0.0)

        # 3. 多模态融合
        output = self.fusion(x, gene_features, additional_features)   # [B, 32]
        #
        # x = x.mean(dim=1)  # -> [B, reduced_dim]
        # x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        # 4. 拼接 + 线性降维
        fused = torch.cat([gene_features, additional_features, output], dim=1)
        output = self.linear(fused)  # [B, 32]

        # 4. MLP 头
        x_m = self.fc_layers(output)
        x_m = torch.clamp(x_m, min=-10.0, max=10.0)
        x_m = torch.sigmoid(x_m)
        return x_m

#---------------------------------w/0 f1
# import torch
# from torch import nn
# import torch.nn.functional as F
# from bi_mamba.bi_mamba import BiMambaWrapper
# from model.fusion import InteractionFusionMamba
#
#
# class SimpleSurvivalModel(nn.Module):
#     def __init__(self,
#                  n_predictors,
#                  n_intervals,
#                  reduced_dim=64,
#                  additional_features_dim=4,
#                  gene_features_dim=326):
#         super(SimpleSurvivalModel, self).__init__()
#
#         # 输入降维
#         self.input_projection = nn.Linear(n_predictors, reduced_dim)
#
#         # 双向 Mamba
#         self.bi_mamba_network = BiMambaWrapper(
#             d_model=reduced_dim,
#             bidirectional=True,
#             bidirectional_strategy="add",
#             bidirectional_weight_tie=True
#         )
#
#         # 3. 拼接 + 线性降维  → 32 维
#         # 拼接后维度：reduced_dim + gene_features_dim + additional_features_dim
#         fusion_in_dim = gene_features_dim + additional_features_dim + 32
#         self.linear = nn.Linear(fusion_in_dim, 32)
#
#         # 多模态融合 → 输出 32 维
#         self.fusion = InteractionFusionMamba(reduced_dim,
#                                              gene_features_dim,
#                                              additional_features_dim,
#                                              32)
#
#         # 3 层 MLP：32 → 64 → 32 → n_intervals
#         self.fc_layers = nn.Sequential(
#             nn.Linear(32, 64),
#             nn.BatchNorm1d(64),
#             nn.ReLU(),
#             nn.Dropout(0.1),
#
#             nn.Linear(64, 32),
#             nn.BatchNorm1d(32),
#             nn.ReLU(),
#             nn.Dropout(0.1),
#
#             nn.Linear(32, n_intervals)
#         )
#
#     def forward(self, x, lengths, gene_features, additional_features):
#         # 1. 降维
#         x = torch.relu(self.input_projection(x))  # [B, L, reduced_dim]
#
#         # 2. 双向 Mamba
#         x = self.bi_mamba_network(x, lengths)  # [B, L, reduced_dim]
#         # x = x.mean(dim=1)  # -> [B, reduced_dim]
#
#         # 3. 把 NaN/Inf 填 0
#         gene_features = torch.nan_to_num(gene_features, nan=0.0, posinf=0.0, neginf=0.0)
#         additional_features = torch.nan_to_num(additional_features, nan=0.0, posinf=0.0, neginf=0.0)
#
#         # 3. 多模态融合
#         output = self.fusion(x, gene_features, additional_features)   # [B, 32]
#
#         # x = x.mean(dim=1)  # -> [B, reduced_dim]
#         # x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
#         # 4. 拼接 + 线性降维
#         fused = torch.cat([gene_features, additional_features, output], dim=1)
#         output = self.linear(fused)  # [B, 32]
#
#         # 4. MLP 头
#         x_m = self.fc_layers(output)
#         x_m = torch.clamp(x_m, min=-10.0, max=10.0)
#         x_m = torch.sigmoid(x_m)
#         return x_m

#---------------------------------w/0 f2
# import torch
# from torch import nn
# import torch.nn.functional as F
# from bi_mamba.bi_mamba import BiMambaWrapper
# from model.fusion import InteractionFusionMamba
#
#
# class SimpleSurvivalModel(nn.Module):
#     def __init__(self,
#                  n_predictors,
#                  n_intervals,
#                  reduced_dim=64,
#                  additional_features_dim=4,
#                  gene_features_dim=326):
#         super(SimpleSurvivalModel, self).__init__()
#
#         # 输入降维
#         self.input_projection = nn.Linear(n_predictors, reduced_dim)
#
#         # 双向 Mamba
#         self.bi_mamba_network = BiMambaWrapper(
#             d_model=reduced_dim,
#             bidirectional=True,
#             bidirectional_strategy="timestepfusion",
#             bidirectional_weight_tie=True
#         )
#
#         # 3. 拼接 + 线性降维  → 32 维
#         # 拼接后维度：reduced_dim + gene_features_dim + additional_features_dim
#         fusion_in_dim = gene_features_dim + additional_features_dim + 32 + 32
#         self.linear = nn.Linear(fusion_in_dim, 32)
#
#         # 多模态融合 → 输出 32 维
#         self.fusion = InteractionFusionMamba(reduced_dim,
#                                              gene_features_dim,
#                                              additional_features_dim,
#                                              32)
#
#         # 3 层 MLP：32 → 64 → 32 → n_intervals
#         self.fc_layers = nn.Sequential(
#             nn.Linear(32, 64),
#             nn.BatchNorm1d(64),
#             nn.ReLU(),
#             nn.Dropout(0.1),
#
#             nn.Linear(64, 32),
#             nn.BatchNorm1d(32),
#             nn.ReLU(),
#             nn.Dropout(0.1),
#
#             nn.Linear(32, n_intervals)
#         )
#
#     def forward(self, x, lengths, gene_features, additional_features):
#         # 1. 降维
#         x = torch.relu(self.input_projection(x))  # [B, L, reduced_dim]
#
#         # 2. 双向 Mamba
#         x = self.bi_mamba_network(x, lengths)  # [B, L, reduced_dim]
#         # x = x.mean(dim=1)  # -> [B, reduced_dim]
#
#         # 3. 把 NaN/Inf 填 0
#         gene_features = torch.nan_to_num(gene_features, nan=0.0, posinf=0.0, neginf=0.0)
#         additional_features = torch.nan_to_num(additional_features, nan=0.0, posinf=0.0, neginf=0.0)
#
#         # 3. 多模态融合
#         #output = self.fusion(x, gene_features, additional_features)   # [B, 32]
#
#         x = x.mean(dim=1)  # -> [B, reduced_dim]
#         x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
#         # 4. 拼接 + 线性降维
#         fused = torch.cat([gene_features, additional_features, x], dim=1)
#         output = self.linear(fused)  # [B, 32]
#
#         # 4. MLP 头
#         x_m = self.fc_layers(output)
#         x_m = torch.clamp(x_m, min=-10.0, max=10.0)
#         x_m = torch.sigmoid(x_m)
#         return x_m


#---------------------------------w/0 mamba
# import torch
# from torch import nn
# import torch.nn.functional as F
# from bi_mamba.bi_mamba import BiMambaWrapper
# from model.fusion import InteractionFusionMamba
#
#
# class SimpleSurvivalModel(nn.Module):
#     def __init__(self,
#                  n_predictors,
#                  n_intervals,
#                  reduced_dim=64,
#                  additional_features_dim=4,
#                  gene_features_dim=326):
#         super(SimpleSurvivalModel, self).__init__()
#
#         # 输入降维
#         self.input_projection = nn.Linear(n_predictors, reduced_dim)
#
#         # 双向 Mamba
#         self.bi_mamba_network = BiMambaWrapper(
#             d_model=reduced_dim,
#             bidirectional=True,
#             bidirectional_strategy="timestepfusion",
#             bidirectional_weight_tie=True
#         )
#
#         # 3. 拼接 + 线性降维  → 32 维
#         # 拼接后维度：reduced_dim + gene_features_dim + additional_features_dim
#         fusion_in_dim = gene_features_dim + additional_features_dim + 32
#         self.linear = nn.Linear(fusion_in_dim, 32)
#
#         # 多模态融合 → 输出 32 维
#         self.fusion = InteractionFusionMamba(reduced_dim,
#                                              gene_features_dim,
#                                              additional_features_dim,
#                                              32)
#
#         # 3 层 MLP：32 → 64 → 32 → n_intervals
#         self.fc_layers = nn.Sequential(
#             nn.Linear(32, 64),
#             nn.BatchNorm1d(64),
#             nn.ReLU(),
#             nn.Dropout(0.1),
#
#             nn.Linear(64, 32),
#             nn.BatchNorm1d(32),
#             nn.ReLU(),
#             nn.Dropout(0.1),
#
#             nn.Linear(32, n_intervals)
#         )
#
#     def forward(self, x, lengths, gene_features, additional_features):
#         # 1. 降维
#         x = torch.relu(self.input_projection(x))  # [B, L, reduced_dim]
#
#         # 2. 双向 Mamba
#         #x = self.bi_mamba_network(x, lengths)  # [B, L, reduced_dim]
#         # x = x.mean(dim=1)  # -> [B, reduced_dim]
#
#         # 3. 把 NaN/Inf 填 0
#         gene_features = torch.nan_to_num(gene_features, nan=0.0, posinf=0.0, neginf=0.0)
#         additional_features = torch.nan_to_num(additional_features, nan=0.0, posinf=0.0, neginf=0.0)
#
#         # 3. 多模态融合
#         output = self.fusion(x, gene_features, additional_features)   # [B, 32]
#
#         # x = x.mean(dim=1)  # -> [B, reduced_dim]
#         # x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
#         # 4. 拼接 + 线性降维
#         fused = torch.cat([gene_features, additional_features, output], dim=1)
#         output = self.linear(fused)  # [B, 32]
#
#         # 4. MLP 头
#         x_m = self.fc_layers(output)
#         x_m = torch.clamp(x_m, min=-10.0, max=10.0)
#         x_m = torch.sigmoid(x_m)
#         return x_m


#---------------------------------w/0 mamba
# import torch
# from torch import nn
# import torch.nn.functional as F
# from bi_mamba.bi_mamba import BiMambaWrapper
# from model.fusion import InteractionFusionMamba
#
#
# class SimpleSurvivalModel(nn.Module):
#     def __init__(self,
#                  n_predictors,
#                  n_intervals,
#                  reduced_dim=64,
#                  additional_features_dim=4,
#                  gene_features_dim=326):
#         super(SimpleSurvivalModel, self).__init__()
#
#         # 输入降维
#         self.input_projection = nn.Linear(n_predictors, reduced_dim)
#
#         # 双向 Mamba
#         self.bi_mamba_network = BiMambaWrapper(
#             d_model=reduced_dim,
#             bidirectional=True,
#             bidirectional_strategy="fwd",
#             bidirectional_weight_tie=True
#         )
#
#         # 3. 拼接 + 线性降维  → 32 维
#         # 拼接后维度：reduced_dim + gene_features_dim + additional_features_dim
#         fusion_in_dim = gene_features_dim + additional_features_dim + 32
#         self.linear = nn.Linear(fusion_in_dim, 32)
#
#         # 多模态融合 → 输出 32 维
#         self.fusion = InteractionFusionMamba(reduced_dim,
#                                              gene_features_dim,
#                                              additional_features_dim,
#                                              32)
#
#         # 3 层 MLP：32 → 64 → 32 → n_intervals
#         self.fc_layers = nn.Sequential(
#             nn.Linear(32, 64),
#             nn.BatchNorm1d(64),
#             nn.ReLU(),
#             nn.Dropout(0.1),
#
#             nn.Linear(64, 32),
#             nn.BatchNorm1d(32),
#             nn.ReLU(),
#             nn.Dropout(0.1),
#
#             nn.Linear(32, n_intervals)
#         )
#
#     def forward(self, x, lengths, gene_features, additional_features):
#         # 1. 降维
#         x = torch.relu(self.input_projection(x))  # [B, L, reduced_dim]
#
#         # 2.  Mamba
#         x = self.bi_mamba_network(x, lengths)  # [B, L, reduced_dim]
#         # x = x.mean(dim=1)  # -> [B, reduced_dim]
#
#         # 3. 把 NaN/Inf 填 0
#         gene_features = torch.nan_to_num(gene_features, nan=0.0, posinf=0.0, neginf=0.0)
#         additional_features = torch.nan_to_num(additional_features, nan=0.0, posinf=0.0, neginf=0.0)
#
#         # 3. 多模态融合
#         output = self.fusion(x, gene_features, additional_features)   # [B, 32]
#
#         # x = x.mean(dim=1)  # -> [B, reduced_dim]
#         # x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
#         # 4. 拼接 + 线性降维
#         fused = torch.cat([gene_features, additional_features, output], dim=1)
#         output = self.linear(fused)  # [B, 32]
#
#         # 4. MLP 头
#         x_m = self.fc_layers(output)
#         x_m = torch.clamp(x_m, min=-10.0, max=10.0)
#         x_m = torch.sigmoid(x_m)
#         return x_m
