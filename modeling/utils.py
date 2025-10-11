import torch
import copy

import os
import numpy as np
from datetime import datetime

import pandas as pd
from scipy import stats

def calculate_integrated_gradients(input_list, model, target_class_index, steps=50, device='cuda:0', baseline_list=None):
    # 将所有的 Tensor 移到 GPU 上并初始化基线和梯度向量
    for i in range(len(input_list)):
        input_list[i] = input_list[i].to(device)

    if baseline_list is None:
        baseline_list = [torch.zeros_like(input_tensor, device=device) for input_tensor in input_list]
    else:
        # 根据 input_list 的形状扩展 baseline_list
        baseline_list = [baseline.to(device).expand_as(input_tensor) for baseline, input_tensor in zip(baseline_list, input_list)]

    integrated_gradients_list = [torch.zeros_like(input_tensor) for input_tensor in input_list]
    diff_list = [(input_tensor - baseline_tensor) / steps for input_tensor, baseline_tensor in zip(input_list, baseline_list)]

    # 对于每个步骤，计算模型的预测和梯度
    for step in range(steps):
        for i in range(len(input_list)):
            # 创建当前步骤的输入列表，其中只有第i个元素是变化的
            current_step_input = input_list[:]  # 使用原始输入列表的副本
            current_step_input[i] = baseline_list[i] + step * diff_list[i]  # 只更新第i个元素
            current_step_input[i].requires_grad_()  # 为当前变量启用梯度跟踪

            # 执行模型前向传播
            preds = model(current_step_input)
            target_preds = preds[0][:, target_class_index]  # 选择目标类别的预测值

            # 计算梯度
            grads = torch.autograd.grad(target_preds, current_step_input[i], retain_graph=True)[0]

            # 检查当前步骤的输入是否与基线相同，如果相同，则梯度设置为零
            mask = (torch.abs(current_step_input[i] - baseline_list[i]) < 1e-6).float()  # 修改
            grads = grads * (1 - mask)

            integrated_gradients_list[i] += grads

    # 将计算的梯度除以步数并转移到 CPU
    for i in range(len(integrated_gradients_list)):
        integrated_gradients_list[i] = (integrated_gradients_list[i] / steps).to('cpu')

    return integrated_gradients_list

class Logger:
    """
    简易训练日志记录器，用于跟踪训练过程并保存模型检查点
    """
    def __init__(self, save_dir='checkpoints', model_name='model', resume=False, use_timestamp=False):
        """
        初始化 Logger
        
        参数:
            save_dir (str): 保存检查点的目录
            model_name (str): 模型名称，用于命名保存的文件
            resume (bool): 是否从上次训练中恢复
            use_timestamp (bool): 是否在文件夹名称中包含时间戳
        """
        self.save_dir = save_dir
        self.model_name = model_name
        self.best_auc = 0.0
        self.best_epoch = -1
        self.best_loss = float('inf')
        self.start_epoch = 0
        self.use_timestamp = use_timestamp
                
        if resume:
            # 查找精确匹配的训练目录
            model_dirs = []
            for d in os.listdir(save_dir):
                # 完全精确匹配：要么完全相同，要么是模型名加时间戳格式
                if d == model_name or (d.startswith(model_name + '_') and len(d.split('_')) >= 2 and d.split('_')[-2].isdigit() and d.split('_')[-1].isdigit()):
                    model_dirs.append(d)
            
            if model_dirs:
                # 按时间戳排序，获取最近的目录
                model_dirs.sort(reverse=True)
                self.log_dir = os.path.join(save_dir, model_dirs[0])
                print(f"继续训练，使用目录: {self.log_dir}")
                
                # 从日志文件中恢复训练历史
                self.log_file = os.path.join(self.log_dir, 'training_log.txt')
                if os.path.exists(self.log_file):
                    self._load_training_history()
            else:
                print("未找到之前的训练记录，将开始新的训练")
                self._create_new_log_dir()
        else:
            # 创建新的保存目录
            self._create_new_log_dir()
    
    def _create_new_log_dir(self):
        """创建新的日志目录"""
        if self.use_timestamp:
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            self.log_dir = os.path.join(self.save_dir, f"{self.model_name}_{timestamp}")
        else:
            self.log_dir = os.path.join(self.save_dir, f"{self.model_name}")
        
        os.makedirs(self.log_dir, exist_ok=True)
        
        # 初始化日志文件
        self.log_file = os.path.join(self.log_dir, 'training_log.txt')
        with open(self.log_file, 'w') as f:
            f.write("epoch,train_loss,valid_loss,auc,is_best\n")
    
    def _load_training_history(self):
        """从日志文件加载训练历史"""
        try:
            with open(self.log_file, 'r') as f:
                lines = f.readlines()[1:]  # 跳过标题行
                if lines:
                    for line in lines:
                        epoch, train_loss, valid_loss, auc, is_best = line.strip().split(',')
                        epoch = int(epoch)
                        auc = float(auc)
                        train_loss = float(train_loss)
                        
                        # 更新最后一个 epoch 和最佳指标
                        self.start_epoch = epoch + 1
                        
                        if is_best.lower() == 'true':
                            self.best_epoch = epoch
                            self.best_auc = auc
                            self.best_loss = train_loss
                    
                    print(f"恢复训练历史: 开始轮次 {self.start_epoch}, 最佳 AUC: {self.best_auc:.4f} (轮次 {self.best_epoch})")
        except Exception as e:
            print(f"加载训练历史时出错: {e}")
            print("将开始新的训练")
            self.start_epoch = 0
            self.best_auc = 0.0
            self.best_epoch = -1
            self.best_loss = float('inf')
    
    def update_best_metrics(self, epoch, train_loss, valid_loss, auc):
        """
        更新最佳指标
        
        参数:
            epoch (int): 当前训练轮次
            train_loss (float): 训练损失
            valid_loss (float): 验证损失
            auc (float): AUC 值
            
        返回:
            bool: 如果当前模型是最佳模型则返回 True
        """
        is_best = auc > self.best_auc
        
        if is_best:
            self.best_auc = auc
            self.best_epoch = epoch
            self.best_loss = valid_loss  # 使用验证损失作为最佳损失
            
        # 记录到日志文件
        with open(self.log_file, 'a') as f:
            f.write(f"{epoch},{train_loss},{valid_loss},{auc},{is_best}\n")
            
        return is_best
    
    def load_latest_checkpoint(self, model, optimizer=None):
        """
        加载最新的检查点以继续训练
        
        参数:
            model (nn.Module): 要加载权重的模型
            optimizer (Optimizer, optional): 优化器，用于恢复训练状态
            
        返回:
            tuple: (model, optimizer, start_epoch)
        """
        latest_path = os.path.join(self.log_dir, f"{self.model_name}_latest.pth")
        if os.path.exists(latest_path):
            checkpoint = torch.load(latest_path, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            
            if optimizer is not None and 'optimizer_state_dict' in checkpoint:
                optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
            print(f"加载最新模型 (epoch {checkpoint['epoch']}, AUC: {checkpoint['auc']:.4f})")
            return model, optimizer, checkpoint['epoch'] + 1
        else:
            print("未找到最新模型文件，将从头开始训练")
            return model, optimizer, 0
    
    def save_checkpoint(self, model, epoch, train_loss, valid_loss, auc, is_best, optimizer=None):
        """
        保存模型检查点
        
        参数:
            model (nn.Module): 要保存的模型
            epoch (int): 当前训练轮次
            train_loss (float): 训练损失
            valid_loss (float): 验证损失
            auc (float): AUC 值
            is_best (bool): 是否是最佳模型
            optimizer (Optimizer, optional): 优化器，用于保存训练状态
        """
        # 保存最新检查点
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'train_loss': train_loss,
            'valid_loss': valid_loss,
            'auc': auc,
            'best_auc': self.best_auc,
            'best_epoch': self.best_epoch
        }
        
        # 如果提供了优化器，也保存其状态
        if optimizer is not None:
            checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        
        # 保存最新模型
        latest_path = os.path.join(self.log_dir, f"{self.model_name}_latest.pth")
        torch.save(checkpoint, latest_path)
        
        # 如果是最佳模型，单独保存一份
        if is_best:
            best_path = os.path.join(self.log_dir, f"{self.model_name}_best.pth")
            torch.save(checkpoint, best_path)
            
            # 保存当前轮次的模型
            epoch_path = os.path.join(self.log_dir, f"{self.model_name}_epoch_{epoch}.pth")
            torch.save(checkpoint, epoch_path)
    
    def load_best_model(self, model):
        """
        加载最佳模型
        
        参数:
            model (nn.Module): 要加载权重的模型
            
        返回:
            nn.Module: 加载了最佳权重的模型
        """
        best_path = os.path.join(self.log_dir, f"{self.model_name}_best.pth")
        if os.path.exists(best_path):
            checkpoint = torch.load(best_path, weights_only=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"加载最佳模型 (epoch {checkpoint['epoch']}, AUC: {checkpoint['auc']:.4f})")
        else:
            print("未找到最佳模型文件")
        return model
    
    def get_training_summary(self):
        """
        获取训练摘要信息
        
        返回:
            str: 训练摘要信息
        """
        return f"最佳模型: Epoch {self.best_epoch}, AUC: {self.best_auc:.4f}, Loss: {self.best_loss:.6f}"

    def plot_training_history(self, figsize=(12, 5), save_fig=True, show_valid_loss=False):
        """
        Plot training history (loss and AUC curves) based on training logs
        
        Args:
            figsize (tuple): Figure size, default is (12, 5)
            save_fig (bool): Whether to save the figure, default is True
            show_valid_loss (bool): Whether to show validation loss, default is False
            
        Returns:
            matplotlib.figure.Figure: The generated figure object
        """
        import matplotlib.pyplot as plt
        
        # Check if log file exists
        if not os.path.exists(self.log_file):
            print(f"Error: Log file {self.log_file} does not exist")
            return None
        
        # Read log file
        try:
            log_data = pd.read_csv(self.log_file)
        except Exception as e:
            print(f"Error reading log file: {e}")
            return None
        
        # Create a figure with two subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)
        
        # Plot loss curves
        ax1.plot(log_data['epoch'], log_data['train_loss'], 'b-', label='Train Loss')
        if show_valid_loss:
            ax1.plot(log_data['epoch'], log_data['valid_loss'], 'r-', label='Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training Loss')
        ax1.legend()
        ax1.grid(True, linestyle='--', alpha=0.6)
        
        # Mark best model points
        best_epochs = log_data[log_data['is_best'] == True]['epoch']
        if not best_epochs.empty:
            for best_epoch in best_epochs:
                best_idx = log_data[log_data['epoch'] == best_epoch].index[0]
                ax1.plot(best_epoch, log_data.loc[best_idx, 'train_loss'], 'go', markersize=8)
                if show_valid_loss:
                    ax1.plot(best_epoch, log_data.loc[best_idx, 'valid_loss'], 'go', markersize=8)
        
        # Plot AUC curve
        ax2.plot(log_data['epoch'], log_data['auc'], 'g-', label='Valid AUC')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('AUC')
        ax2.set_title('AUC Value')
        ax2.legend()
        ax2.grid(True, linestyle='--', alpha=0.6)
        
        # Mark best model points
        if not best_epochs.empty:
            for best_epoch in best_epochs:
                best_idx = log_data[log_data['epoch'] == best_epoch].index[0]
                ax2.plot(best_epoch, log_data.loc[best_idx, 'auc'], 'ro', markersize=8, label='Best Model' if best_epoch == best_epochs.iloc[0] else "")
        
        plt.tight_layout()
        
        # Save figure
        if save_fig:
            fig_path = os.path.join(self.log_dir, f"{self.model_name}_training_curve.png")
            plt.savefig(fig_path, dpi=300, bbox_inches='tight')
            print(f"Training curve saved to: {fig_path}")
        
        return fig

