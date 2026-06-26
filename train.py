import os
import torch
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold, train_test_split
from data.DataLoad import ClinicalDataset, collate_fn
import numpy as np
import pandas as pd
from survival.survival_net import SimpleSurvivalModel
from data.Count_the_number_of_segments import calculate_max_segments
import survival.nnet_survival_pytorch as nnet_survival_pytorch
from model.pad_feature import pad_patient_features
from lifelines.utils import concordance_index
import warnings
import random

warnings.filterwarnings("ignore", category=UserWarning, module="torch._utils")


def set_global_seed(seed):
    """设置全局随机种子，确保实验可复现"""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main(seed=42):
    set_global_seed(seed)
    print(f"Global seed set to: {seed}")

    # ---------- 时间间隔 ----------
    fixed_interval_width = 0
    if fixed_interval_width:
        breaks = np.arange(0., 365. * 3, 365. / 6)
        n_intervals = len(breaks) - 1
        timegap = breaks[1:] - breaks[:-1]
    else:
        halflife = 365. * 2
        breaks = -np.log(1 - np.arange(0.0, 0.96, 0.05)) * halflife / np.log(2)
        n_intervals = len(breaks) - 1
        timegap = breaks[1:] - breaks[:-1]

    deadline = pd.to_datetime("2024/12/20", format="%Y/%m/%d")
    max_segments = calculate_max_segments(
        r'')

    data_dir = ''
    full_file_path = r''
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using {device} device")

    n_predictors = 768
    learning_rate = 0.001
    weight_decay = 1e-3

    dataset = ClinicalDataset(data_dir=data_dir, file_path=full_file_path)

    # 获取所有标签用于分层抽样
    all_survival_status = [dataset[i]['survival_status'] for i in range(len(dataset))]

    # ========== 1. 划分固定测试集（20%） ==========
    print(f"\n========== 划分固定测试集（20%） ==========")
    train_val_indices, test_indices = train_test_split(
        range(len(dataset)),
        test_size=0.2,
        stratify=all_survival_status,
        random_state=seed,
        shuffle=True
    )

    test_dataset = Subset(dataset, test_indices)
    print(f"固定测试集: {len(test_dataset)} 样本")

    # 创建测试集DataLoader（只需创建一次）
    def worker_init_fn(worker_id):
        worker_seed = seed + worker_id
        np.random.seed(worker_seed)
        random.seed(worker_seed)

    test_loader = DataLoader(test_dataset, batch_size=len(test_dataset),
                             shuffle=False, collate_fn=collate_fn,
                             worker_init_fn=worker_init_fn)

    # ========== 2. 对剩余数据做5折交叉验证 ==========
    print(f"\n========== 对训练+验证数据（80%）进行5折分层交叉验证 ==========")
    train_val_status = [dataset[i]['survival_status'] for i in train_val_indices]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    fold_test_results = []  # 记录每折在固定测试集上的结果
    best_fold_info = None

    for fold, (train_idx, val_idx) in enumerate(
            skf.split(train_val_indices, train_val_status)):
        print(f"\n========== Fold {fold + 1} ==========")

        # 将索引映射回原始数据集
        train_indices = [train_val_indices[i] for i in train_idx]
        val_indices = [train_val_indices[i] for i in val_idx]

        train_sub = Subset(dataset, train_indices)
        val_sub = Subset(dataset, val_indices)

        print(f"训练集: {len(train_sub)} 样本 | 验证集: {len(val_sub)} 样本")

        # 3. DataLoader
        train_loader = DataLoader(train_sub, batch_size=len(train_sub),
                                  shuffle=True, collate_fn=collate_fn,
                                  worker_init_fn=worker_init_fn)
        val_loader = DataLoader(val_sub, batch_size=len(val_sub),
                                shuffle=False, collate_fn=collate_fn,
                                worker_init_fn=worker_init_fn)

        # 4. 模型、优化器、损失
        model = SimpleSurvivalModel(n_predictors=n_predictors,
                                    n_intervals=n_intervals).to(device)
        optimizer = torch.optim.Adam(model.parameters(),
                                     lr=learning_rate,
                                     weight_decay=weight_decay)
        my_loss = nnet_survival_pytorch.surv_likelihood(n_intervals)

        # 5. 训练超参
        epochs, patience, warmup_epochs = 500, 15, 50
        best_val_cindex = -1
        best_model_state = None
        no_improvement_count = 0

        # C-index计算函数
        def compute_cindex(loader):
            """对给定 loader 计算 3 年 C-index"""
            all_data = [loader.dataset[i] for i in range(len(loader.dataset))]
            case_histories = [d['case_histories'] for d in all_data]
            surv_status = np.array([d['survival_status'] for d in all_data])
            diag_time = [d['diagnosis_time'] for d in all_data]
            death_time = [d['death_time'] for d in all_data]
            add_feat = torch.tensor(np.array([d['additional_features'] for d in all_data]),
                                    dtype=torch.float32).to(device)
            gene_feat = torch.tensor(np.array([d['gene_features'] for d in all_data]),
                                     dtype=torch.float32).to(device)
            pad, leng = pad_patient_features(case_histories, max_segments)
            pad, leng = pad.to(device, dtype=torch.float32), leng.to(device, dtype=torch.long)

            with torch.no_grad():
                y_pred = model(pad, leng, gene_feat, add_feat).squeeze().cpu().numpy()

            diag_dt = pd.to_datetime(pd.Series(diag_time), format="%Y/%m/%d")
            death_dt = pd.to_datetime(pd.Series(death_time), format="%Y/%m/%d", errors='coerce')
            surv_dt = (death_dt - diag_dt).dt.days
            surv_dt = surv_dt.copy()
            surv_dt[death_dt.isnull()] = (deadline - diag_dt[death_dt.isnull()]).dt.days

            idx_3yr = np.nonzero(breaks > 365 * 3)[0][0]
            surv_3yr = np.cumprod(y_pred[:, :idx_3yr], axis=1)[:, -1]
            return float(concordance_index(surv_dt, surv_3yr, surv_status))

        # 6. 训练循环
        for epoch in range(epochs):
            # ---------- 训练 ----------
            model.train()
            total_loss = 0
            for batch in train_loader:
                (patient_id, medical_desc, diagnosis_time, batch_surv_status,
                 death_time, additional_features, gene_features) = \
                    (batch['patient_id'], batch['case_histories'], batch['diagnosis_time'],
                     batch['survival_status'], batch['death_time'],
                     batch['additional_features'], batch['gene_features'])

                pad_feat, lengths = pad_patient_features(medical_desc, max_segments)
                pad_feat, lengths = pad_feat.to(device), lengths.to(device)
                additional_features = additional_features.to(device)
                gene_features = gene_features.to(device)

                diag_dt = pd.to_datetime(pd.Series(diagnosis_time), format="%Y/%m/%d")
                death_dt = pd.to_datetime(pd.Series(death_time), format="%Y/%m/%d", errors='coerce')
                loss_dt = deadline - diag_dt
                surv_dt = death_dt - diag_dt
                failed = surv_dt < loss_dt
                t = surv_dt.copy()
                t[~failed] = loss_dt[~failed]
                t_days = t.dt.days
                y = nnet_survival_pytorch.make_surv_array(t_days, failed, breaks)
                y_tensor = torch.tensor(y, dtype=torch.float32).to(device)

                pred = model(pad_feat, lengths, gene_features, additional_features)
                loss = my_loss(pred, y_tensor)

                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            # ---------- 验证 ----------
            model.eval()
            val_cindex = compute_cindex(val_loader)

            print(f"Epoch {epoch + 1:3d} | 验证集 C-index={val_cindex:.4f}")

            # ---------- 早停 ----------
            if epoch >= warmup_epochs - 1:
                if val_cindex > best_val_cindex:
                    best_val_cindex = val_cindex
                    best_model_state = model.state_dict()
                    no_improvement_count = 0
                else:
                    no_improvement_count += 1
                if no_improvement_count >= patience:
                    print(f"🛑 早停触发！最佳验证 C-index={best_val_cindex:.4f}")
                    break
            else:
                print(f"Epoch {epoch + 1} 在预热阶段，不早停")

        # ========== 7. 在固定测试集上评估 ==========
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
        model.eval()

        print(f"\n在固定测试集上评估（第{fold + 1}折模型）...")
        test_cindex = compute_cindex(test_loader)
        fold_test_results.append((fold + 1, test_cindex))
        print(f"Fold {fold + 1} 测试集 C-index: {test_cindex:.6f}")

        # 记录最佳模型信息
        if best_fold_info is None or test_cindex > best_fold_info['cindex']:
            best_fold_info = {
                'fold': fold + 1,
                'cindex': test_cindex,
                'model_state': best_model_state
            }

    # ========== 8. 结果汇总 ==========
    print("\n========== 5 折交叉验证结果汇总（在固定测试集上） ==========")
    for fold, cindex in fold_test_results:
        print(f"Fold {fold}: C-index = {cindex:.6f}")

    c_list = [c for _, c in fold_test_results]
    mean_c, std_c = np.mean(c_list), np.std(c_list)
    print(f"\n总体性能: {mean_c:.4f} ± {std_c:.4f}")

    # 保存最佳模型
    if best_fold_info is not None:
        save_path = f"best_survival_model_fold_{best_fold_info['fold']}.pth"
        torch.save(best_fold_info['model_state'], save_path)
        print(f"\n已保存最佳模型（第 {best_fold_info['fold']} 折，"
              f"C-index={best_fold_info['cindex']:.6f}）到 {save_path}")


if __name__ == "__main__":
    main(seed=42)