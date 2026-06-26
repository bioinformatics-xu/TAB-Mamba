import torch

def pad_patient_features(patient_features, max_length):
    """
    Convert the nested list patient_features into a tensor of shape [batch_size, max_length, hidden_size],
    and pad shorter medical record descriptions with zeros.

    Parameters:
        patient_features: List[List[Tensor]], where each Tensor has shape (num_segments, hidden_size)
        max_length: int, the maximum length of medical record descriptions for each patient

    Returns:
        padded_features: Tensor, shape [batch_size, max_length, hidden_size]
        lengths: Tensor, shape [batch_size], recording the actual length of medical record descriptions for each patient
    """
    if not patient_features:
        raise ValueError("patient_features cannot be empty")

    # Get the total number of segments for each patient's medical record description
    lengths = [sum(features.size(0) for features in patient) for patient in patient_features]

    # Get hidden_size
    hidden_size = patient_features[0][0].size(1)

    # Initialize the padded tensor
    padded_features = torch.zeros(len(patient_features), max_length, hidden_size)

    # Iterate over each patient
    for i, patient in enumerate(patient_features):
        offset = 0  # Starting position of the current medical record description
        for features in patient:
            num_segments = features.size(0)
            if offset + num_segments <= max_length:
                # Add a dimension to make its shape [1, num_segments, hidden_size]
                features = features.unsqueeze(0)
                padded_features[i, offset:offset + num_segments, :] = features
            else:
                # If exceeding max_length, truncate
                padded_features[i, offset:max_length, :] = features[:max_length - offset, :]
            offset += num_segments

    # Convert lengths to tensor
    lengths = torch.tensor(lengths, dtype=torch.int64)

    return padded_features, lengths