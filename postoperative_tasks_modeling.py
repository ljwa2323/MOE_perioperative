import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from modeling.dataloader import INSPIRE
from modeling.model1 import MoEPredModel  # 修改: 从 model1 导入 MoEPredModel
from modeling.utils import Logger

from tqdm import tqdm
import numpy as np
import json
import random
import pandas as pd
import os
import datetime

from sklearn.metrics import accuracy_score, recall_score, \
                            precision_score, f1_score, roc_auc_score, \
                            average_precision_score

# ============================================================================
# 参数配置
# ============================================================================

# 任务配置
task_name = 'death_30d'
y_index = 0

# 设备配置
device = torch.device("cuda:2")

# 模型配置 - 修改为 MoEPredModel 的参数
static_input_size = 35 + 35 + 45  # 115: x_s + lab + mask_lab
dynamic_input_size = 72 + 71      # 143: vit + mask_vit
num_experts = 4                    # 专家数量
expert_hidden_size = 128           # 专家隐藏层大小
static_hidden_size = 64           # 静态特征提取器隐藏层大小
router_hidden_size = 32           # Router 隐藏层大小
output_size_list = [1]             # 输出维度
type_list = ["cat"]                # 输出类型
expert_model = "lstm"              # 专家模型类型: "gru", "lstm", "bigru", "bilstm", "biattgru", "biattlstm"
pred_hidden_size = 128            # 预测层隐藏层大小

# 训练参数
EPOCHS = 100
lr = 0.001
weight_decay = 0.001
batch_size = 150
batch_size_val = 150
best_auc = 0.5
no_improvement_count = 0
max_iter_train = 20
max_iter_val = 1
tol_count = 10

# ============================================================================
# 初始化 Logger
# ============================================================================
logger = Logger(save_dir='checkpoints', model_name=task_name + "_postop_pred_moe_huaxi", resume=True)

# ============================================================================
# 加载数据
# ============================================================================
print("加载数据...")
ds = pd.read_csv("/home/luojiawei/MOE_project/ds_id_huaxi.csv", header=0)

train_datasets = []
for i in [0, 1]:
    train_datasets.append(INSPIRE(
        "/data/MOE_project_data/huaxi/",
        ds[(ds['dataset'] == 1) & (ds[task_name] == i)],
        id_col="op_id",
        param_path="/home/luojiawei/MOE_project/param_folder_huaxi"
    ))

valid_datasets = []
for i in [0, 1]:
    valid_datasets.append(INSPIRE(
        "/data/MOE_project_data/huaxi/",
        ds[(ds['dataset'] == 3) & (ds[task_name] == i)],
        id_col="op_id",
        param_path="/home/luojiawei/MOE_project/param_folder_huaxi"
    ))

print("数据加载完成!")

# ============================================================================
# 创建模型
# ============================================================================
print("创建 MoE 模型...")
model = MoEPredModel(
    static_input_size=static_input_size,
    dynamic_input_size=dynamic_input_size,
    num_experts=num_experts,
    expert_hidden_size=expert_hidden_size,
    static_hidden_size=static_hidden_size,
    router_hidden_size=router_hidden_size,
    output_size_list=output_size_list,
    type_list=type_list,
    expert_model=expert_model,
    pred_hidden_size=pred_hidden_size
)
model = model.to(device)

print(f"模型参数数量: {model.count_parameters():,}")
print(f"专家模型类型: {expert_model}")
print(f"专家数量: {num_experts}")

# ============================================================================
# 创建优化器和损失函数
# ============================================================================
optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

if output_size_list[0] > 1:
    loss_fn = nn.CrossEntropyLoss().to(device)
else:
    loss_fn = nn.BCEWithLogitsLoss()

# ============================================================================
# 训练循环
# ============================================================================
print("开始训练...")
for epoch in range(EPOCHS):
    print(f"Epoch {epoch+1}/{EPOCHS}")
    model.train()
    epoch_train_loss = 0.0
    
    # 创建训练数据加载器
    data_loaders = [dataset.iterate_batch(batch_size, normalize=True) for dataset in train_datasets]
    
    # 使用tqdm显示counter的进度
    pbar = tqdm(total=max_iter_train, desc=f"Epoch {epoch+1}/{EPOCHS}")
    counter = 1
    while counter <= max_iter_train:
        running_loss = 0.0
        y_true, y_pred = [], []
        
        # 获取每个数据加载器的下一批数据
        data_batches = []
        for loader_index, loader in enumerate(data_loaders):
            try:
                batch, ids = next(loader)
            except StopIteration:
                # 重新创建生成器
                loader = train_datasets[loader_index].iterate_batch(batch_size, normalize=True)
                batch, ids = next(loader)
                # 更新 data_loaders 列表中的生成器
                data_loaders[loader_index] = loader
            data_batches.append(batch)
        
        # 处理所有批次的数据
        for batch in data_batches:
            # 准备批次数据
            batch_x_static = []
            batch_x_dynamic = []
            batch_y_true = []
            
            for i in range(len(batch)):
                datas = batch[i]
                
                lab, mask_lab, vit, mask_vit, _, x_s, y_static, y_mask1 = datas
     
                # 将 lab 和 mask_lab 合并 (1-mask_lab 使1代表缺失)
                lab_c = torch.cat((lab, 1-mask_lab), dim=-1)
                
                # 将筛选后的 vit 和 mask_vit 合并 (1-mask_vit 使1代表缺失)
                vit_c = torch.cat((vit, 1-mask_vit), dim=-1)  # [seq_len, dynamic_features]

                # 静态特征 - 确保是 1D tensor
                x_s_c = torch.cat([x_s, lab_c], dim=-1)  # [static_features]
                # 如果有额外的维度，压缩掉
                if len(x_s_c.shape) > 1:
                    x_s_c = x_s_c.squeeze()
                
                # 收集数据
                batch_x_static.append(x_s_c)
                batch_x_dynamic.append(vit_c.to(device))  # 保持为 [seq_len, features]，支持变长序列
                batch_y_true.append(y_static[:, y_index:(y_index+1)])
            
            # 堆叠静态特征
            x_static_batch = torch.stack(batch_x_static, dim=0).to(device)  # [batch_size, static_features]
            
            # 动态特征保持为列表（支持变长序列）
            x_dynamic_batch = batch_x_dynamic  # list of [seq_len_i, dynamic_features]
            
            # 更新模型输入
            inputs = [x_static_batch, x_dynamic_batch]
            
            # 获取模型预测
            yhat_list = model(inputs)
            y_pred.append(yhat_list[0])
            y_true.extend(batch_y_true)

        y_pred = torch.cat(y_pred, dim=0)
        y_true = torch.cat(y_true, dim=0)
        if output_size_list[0] == 1:
            y_true = (y_true > 0).float().to(device)
        else:
            y_true = y_true.to(torch.int64).to(device).reshape(-1)
        
        # 计算损失
        loss = loss_fn(y_pred, y_true)
        running_loss += loss.cpu().item()
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        epoch_train_loss += running_loss
        
        # 更新进度条，并显示当前loss
        pbar.set_postfix({"Loss": f"{running_loss:.6f}"})
        pbar.update(1)
        
        counter += 1
    
    pbar.close()
    print(f"Epoch {epoch+1}/{EPOCHS} 完成, 平均训练损失: {epoch_train_loss/counter:.6f}")

    avg_train_loss = epoch_train_loss / counter  # 计算平均训练损失

    # 验证阶段
    print("开始在验证集上测试...")
    model.eval()
    valid_loss = 0.0
    y_true, y_pred = [], []

    with torch.no_grad():
        # 创建验证数据加载器
        data_loaders = [dataset.iterate_batch(batch_size_val, normalize=True) for dataset in valid_datasets]
        
        # 使用tqdm显示验证进度
        pbar_val = tqdm(total=max_iter_val, desc="验证")
        counter = 1
        while counter <= max_iter_val:
            for loader in data_loaders:
                try:
                    data_batch, ids = next(loader)
                except StopIteration:
                    break

                # 准备批次数据
                batch_x_static = []
                batch_x_dynamic = []
                batch_y_true = []
                
                for i in range(len(data_batch)):
                    datas = data_batch[i]
                    
                    lab, mask_lab, vit, mask_vit, _, x_s, y_static, y_mask1 = datas
                        
                    # 将 lab 和 mask_lab 合并 (1-mask_lab 使1代表缺失)
                    lab_c = torch.cat((lab, 1-mask_lab), dim=-1)
                    
                    # 将筛选后的 vit 和 mask_vit 合并 (1-mask_vit 使1代表缺失)
                    vit_c = torch.cat((vit, 1-mask_vit), dim=-1)  # [seq_len, dynamic_features]

                    # 静态特征 - 确保是 1D tensor
                    x_s_c = torch.cat([x_s, lab_c], dim=-1)  # [static_features]
                    # 如果有额外的维度，压缩掉
                    if len(x_s_c.shape) > 1:
                        x_s_c = x_s_c.squeeze()
                    
                    # 收集数据
                    batch_x_static.append(x_s_c)
                    batch_x_dynamic.append(vit_c.to(device))
                    batch_y_true.append(y_static[:, y_index:(y_index+1)])
                
                # 堆叠静态特征
                x_static_batch = torch.stack(batch_x_static, dim=0).to(device)
                
                # 动态特征保持为列表
                x_dynamic_batch = batch_x_dynamic
                
                # 更新模型输入
                inputs = [x_static_batch, x_dynamic_batch]
                
                # 获取模型预测
                yhat_list = model(inputs)
                y_pred.append(yhat_list[0])
                y_true.extend(batch_y_true)

            pbar_val.update(1)
            counter += 1
        
        pbar_val.close()

        # 在验证循环结束后计算损失和AUC
        y_pred = torch.cat(y_pred, dim=0)
        y_true = torch.cat(y_true, dim=0)
        if output_size_list[0] == 1:
            y_true = (y_true > 0).float().to(device)
        else:
            y_true = y_true.to(torch.int64).to(device).reshape(-1)
        # 验证时使用原始损失函数
        loss = loss_fn(y_pred, y_true)
        valid_loss += loss.cpu().item()
        
        # 将模型输出转换为概率
        y_pred_prob = y_pred.cpu().numpy()
        y_true_np = y_true.cpu().numpy()

        # 计算AUC
        if output_size_list[0] == 1:
            auc = roc_auc_score(y_true_np, y_pred_prob)
        else:
            auc = roc_auc_score(y_true_np, y_pred_prob, average='macro', multi_class='ovr')
        print("Valid loss: {:.6f}, AUC: {:.6f}".format(valid_loss, auc))

        # 使用记录器保存检查点
        is_best = logger.update_best_metrics(epoch, avg_train_loss, valid_loss, auc)
        
        logger.save_checkpoint(
            model=model,
            epoch=epoch,
            train_loss=avg_train_loss,
            valid_loss=valid_loss,
            auc=auc,
            is_best=is_best,
            optimizer=optimizer
        )
        
        if is_best:
            no_improvement_count = 0
            print("模型已更新")
        else:
            no_improvement_count += 1
        
        if no_improvement_count == tol_count:
            print(f"Early stopping at epoch {epoch}")
            break

print("训练完成！")
