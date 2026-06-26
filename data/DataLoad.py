import os
import pandas as pd
import torch
from torch.utils.data import Dataset

import numpy as np

class ClinicalDataset(Dataset):
    def __init__(self, data_dir, file_path, max_length=512, cache_dir='cached_features'):
        self.data_dir = data_dir
        self.max_length = max_length
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)

        self.patient_id = []
        self.case_histories = []
        self.diagnosis_time = []
        self.survival_status = []
        self.death_time = []
        self.additional_features = []  # Additional clinical features
        self.gene_features = []  # Genomic features

        # Initialize BERT encoder (used only when re-extraction is needed)
        self.bert_encoder = BertTextEncoder(language='en', use_finetune=False)
        self.tokenizer = self.bert_encoder.get_tokenizer()

        excel_file = os.path.join(data_dir, file_path)
        self.dataframe = pd.read_excel(excel_file)
        self.case_history_columns = [col for col in self.dataframe.columns if col.startswith('MedicalRecordDescription')]

        # Additional feature columns
        self.additional_columns = [
            'Age', 'Group_A1_B0', 'IPI', 'P53_0Negative_1Positive', 'CD20_0Negative_1Positive',
            'CD10_0Negative_1Positive', 'BCL6_0Negative_1Positive', 'EBER_0Negative_1Positive'
            # , 'CD10_0Negative_1Positive', 'StageI_0No_1Yes', 'StageII_0No_1Yes', 'StageIII_0No_1Yes', 'StageIV_0No_1Yes',, 'CD10_0Negative_1Positive',
            # 'CMYC_0Negative_1Positive', 'SeverelyAffectedOtherSites', 'P53_0Negative_1Positive', 'BCL6_0Negative_1Positive', 'EBER_0Negative_1Positive', 'A_0No_1Yes', 'B_0No_1Yes', 'BCL2_0Negative_1Positive'
        ]

        # Exclude specified columns to determine genomic feature columns
        excluded_columns = self.additional_columns + [
            'HospitalID', 'MedicalRecordDescription1', 'MedicalRecordDescription2', 'MedicalRecordDescription3',
            'MedicalRecordDescription4', 'MedicalRecordDescription5', 'MedicalRecordDescription6',
            'MedicalRecordDescription7', 'MedicalRecordDescription8', 'MedicalRecordDescription9',
            'MedicalRecordDescription10', 'MedicalRecordDescription11', 'MedicalRecordDescription12',
            'MedicalRecordDescription13', 'MedicalRecordDescription14', 'MedicalRecordDescription15',
            'MedicalRecordDescription16', 'MedicalRecordDescription17', 'MedicalRecordDescription18',
            'MedicalRecordDescription19', 'MedicalRecordDescription20', 'DiagnosisTime', 'DeathTime',
            'SurvivalStatusAtReview', 'SeverelyAffectedOtherSites', 'Age', 'Gender', 'Stage', 'Group_A1_B0',
            'IPI', 'GCB_0No_1Yes', 'BCL2_0Negative_1Positive', 'P53_0Negative_1Positive',
            'CD20_0Negative_1Positive', 'CD10_0Negative_1Positive', 'BCL6_0Negative_1Positive',
            'CMYC_0Negative_1Positive', 'EBER_0Negative_1Positive'
        ] + self.case_history_columns
        self.gene_columns = [col for col in self.dataframe.columns if col not in excluded_columns]

        for index, row in self.dataframe.iterrows():
            patient_id = str(row['HospitalID'])
            self.patient_id.append(patient_id)
            case_histories_features = self.load_or_extract_features(patient_id, row)
            self.case_histories.append(case_histories_features)
            self.diagnosis_time.append(row['DiagnosisTime'])
            self.survival_status.append(row['SurvivalStatusAtReview'])
            self.death_time.append(row['DeathTime'])

            # Extract additional feature columns
            additional_features = row[self.additional_columns].values.astype(np.float32)
            self.additional_features.append(additional_features)

            # Extract genomic feature columns
            gene_features = row[self.gene_columns].values.astype(np.float32)
            self.gene_features.append(gene_features)

    def load_or_extract_features(self, patient_id, row):
        cache_file = os.path.join(self.cache_dir, f"{patient_id}.pt")
        if os.path.exists(cache_file):
            # Load from cache directly
            return torch.load(cache_file)
        else:
            # Extract and cache
            features = self.process_case_histories(row)
            torch.save(features, cache_file)
            return features

    def process_case_histories(self, row):
        case_histories_features = []
        for col in self.case_history_columns:
            if pd.notna(row[col]):
                case_history_features = self.process_case_history(row[col])
                case_histories_features.append(case_history_features)
        return case_histories_features

    def process_case_history(self, text):
        segments = [text[i:i + self.max_length] for i in range(0, len(text), self.max_length)]
        encoded_segments = []
        for segment in segments:
            encoded = self.tokenizer.encode_plus(
                segment,
                return_tensors="pt",
                max_length=self.max_length,
                padding="max_length",
                truncation=True
            )
            text_tensor = torch.stack([
                encoded['input_ids'].squeeze(0),
                encoded['attention_mask'].squeeze(0),
                encoded['token_type_ids'].squeeze(0)
            ], dim=0).unsqueeze(0)
            text_feature = self.bert_encoder(text_tensor).squeeze(0)
            encoded_segments.append(text_feature)
        return torch.stack(encoded_segments, dim=0)

    def __len__(self):
        return len(self.patient_id)

    def __getitem__(self, idx):
        return {
            'patient_id': self.patient_id[idx],
            'case_histories': self.case_histories[idx],
            'diagnosis_time': self.diagnosis_time[idx],
            'survival_status': self.survival_status[idx],
            'death_time': self.death_time[idx],
            'additional_features': self.additional_features[idx],
            'gene_features': self.gene_features[idx]
        }

def collate_fn(batch):
    patient_id = [item['patient_id'] for item in batch]
    diagnosis_time = [item['diagnosis_time'] for item in batch]
    survival_status = [item['survival_status'] for item in batch]
    death_time = [item['death_time'] for item in batch]
    case_histories = [item['case_histories'] for item in batch]
    additional_features = torch.tensor(np.array([item['additional_features'] for item in batch]), dtype=torch.float32)
    gene_features = torch.tensor(np.array([item['gene_features'] for item in batch]), dtype=torch.float32)

    return {
        'patient_id': patient_id,
        'case_histories': case_histories,
        'diagnosis_time': diagnosis_time,
        'survival_status': survival_status,
        'death_time': death_time,
        'additional_features': additional_features,
        'gene_features': gene_features
    }