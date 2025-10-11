import torch
import torch.nn as nn
import torch.nn.functional as F

class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(MLP, self).__init__()
        self.layer1 = nn.Linear(input_size, hidden_size)
        self.layer2 = nn.Linear(hidden_size, output_size)
        self.activation = nn.Tanh()
        self.init_weights()

    def forward(self, x):
        x = self.layer1(x)
        x = self.activation(x)
        output = self.layer2(x)
        return output

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)



class LSTM(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(LSTM, self).__init__()
        
        self.hidden_size = hidden_size
        
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        
        # 输出层
        self.fc_out = nn.Linear(hidden_size, output_size)
        
        self.init_weights()
        
    def init_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name:
                nn.init.xavier_normal_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
        
    def forward(self, x):
        # LSTM 输出
        lstm_out, _ = self.lstm(x)  # lstm_out: [batch_size, seq_len, hidden_size]
        
        # 取最后一个时间步的输出
        last_output = lstm_out[:, -1, :]
        
        # 输出层
        output = self.fc_out(last_output)
        
        return output

class BiLSTM(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(BiLSTM, self).__init__()
        
        self.hidden_size = hidden_size
        
        # 双向 LSTM 参数
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True, bidirectional=True)
        
        # 输出层
        self.fc_out = nn.Linear(2 * hidden_size, output_size)
        
        self.init_weights()
        
    def init_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name:
                nn.init.xavier_normal_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
        
    def forward(self, x):
        batch_size = x.size(0)
        
        # LSTM 输出
        lstm_out, _ = self.lstm(x)  # lstm_out: [batch_size, seq_len, 2 * hidden_size]
        
        # 取最后一个时间步的输出
        last_output = lstm_out[:, -1, :]
        
        # 输出层
        output = self.fc_out(last_output)
        
        return output


class BiLSTMWithAttention(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(BiLSTMWithAttention, self).__init__()
        
        self.hidden_size = hidden_size
        
        # 双向 LSTM 参数
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True, bidirectional=True)
        
        # Attention 层
        self.attention = nn.Linear(2 * hidden_size, 1)
        
        # 输出层
        self.fc_out = nn.Linear(2 * hidden_size, output_size)
        
        self.init_weights()
        
    def init_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name:
                nn.init.xavier_normal_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
        
    def forward(self, x):
        batch_size = x.size(0)
        
        # LSTM 输出
        lstm_out, _ = self.lstm(x)  # lstm_out: [batch_size, seq_len, 2 * hidden_size]
        
        # Attention 权重
        attention_weights = torch.softmax(self.attention(lstm_out), dim=1)
        
        # 加权求和得到上下文向量
        context_vector = torch.sum(attention_weights * lstm_out, dim=1)
        
        # 输出层
        output = self.fc_out(context_vector)
        
        return output


class GRU(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(GRU, self).__init__()
        
        self.hidden_size = hidden_size
        
        # 使用整个 GRU 层而不是 GRUCell
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        
        # 输出层
        self.fc_out = nn.Linear(hidden_size, output_size)
        
        self.init_weights()
        
    def init_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name:
                nn.init.xavier_normal_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
        
    def forward(self, x):
        # GRU 输出
        gru_out, _ = self.gru(x)  # gru_out: [batch_size, seq_len, hidden_size]
        
        # 取最后一个时间步的输出
        last_output = gru_out[:, -1, :]
        
        # 输出层
        output = self.fc_out(last_output)
        
        return output
    
class BiGRU(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(BiGRU, self).__init__()
        
        self.hidden_size = hidden_size
        
        # 双向 GRU 参数
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True, bidirectional=True)
        
        # 输出层
        self.fc_out = nn.Linear(2 * hidden_size, output_size)
        
        self.init_weights()
        
    def init_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name:
                nn.init.xavier_normal_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
        
    def forward(self, x):
        batch_size = x.size(0)
        
        # GRU 输出
        gru_out, _ = self.gru(x)  # gru_out: [batch_size, seq_len, 2 * hidden_size]
        
        # 取最后一个时间步的输出
        last_output = gru_out[:, -1, :]
        
        # 输出层
        output = self.fc_out(last_output)
        
        return output

class BiGRUWithAttention(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(BiGRUWithAttention, self).__init__()
        
        self.hidden_size = hidden_size
        
        # 双向 GRU 参数
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True, bidirectional=True)
        
        # 注意力层
        self.attention = nn.Linear(2 * hidden_size, 1)
        
        # 输出层
        self.fc_out = nn.Linear(2 * hidden_size, output_size)
        
        self.init_weights()
        
    def init_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name:
                nn.init.xavier_normal_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)
        
    def forward(self, x):
        batch_size = x.size(0)
        
        # GRU 输出
        gru_out, _ = self.gru(x)  # gru_out: [batch_size, seq_len, 2 * hidden_size]
        
        # 注意力权重
        attention_weights = torch.softmax(self.attention(gru_out), dim=1)
        
        # 加权求和得到上下文向量
        context_vector = torch.sum(attention_weights * gru_out, dim=1)
        
        # 输出层
        output = self.fc_out(context_vector)
        
        return output

class PredModel(nn.Module):
    def __init__(self, input_size_list, hidden_size_list, model_list, \
                 output_size_list, type_list):
        super().__init__()
        self.models = nn.ModuleList()
        for i, model_name in enumerate(model_list):
            model_class = MODEL_LIST[model_name]
            self.models.append(model_class(input_size_list[i], hidden_size_list[i], input_size_list[i]))

        self.input_size_list = input_size_list
        self.hidden_size_list = hidden_size_list
        self.model_list = model_list
        self.output_size_list = output_size_list
        self.type_list = type_list
        
        self.pred_module_list = nn.ModuleList()
        for i, output_size in enumerate(output_size_list):
            if type_list[i] == "cat":
                if output_size == 1:
                    self.pred_module_list.append(nn.Sequential(MLP(sum(self.input_size_list), 200, output_size), nn.Sigmoid()))
                elif output_size >= 2:
                    self.pred_module_list.append(nn.Sequential(MLP(sum(self.input_size_list), 200, output_size), nn.Softmax(dim=-1)))
            elif type_list[i] == "num":
                self.pred_module_list.append(MLP(sum(self.input_size_list), 200, output_size))

    def forward(self, x_list):

        hidden_list = []
        for i, model_name in enumerate(self.model_list):
            if model_name == 'mlp':
                output = self.models[i](x_list[i]).squeeze(1)
            elif model_name in ['lstm',"gru","bilstm",'bigru','biattlstm','biattgru'] :
                output = self.models[i](x_list[i])
            hidden_list.append(output)

        hiddens = torch.cat(hidden_list, dim=-1)

        output_list = []
        for pred_module in self.pred_module_list:
            output = pred_module(hiddens)
            output_list.append(output)
        return output_list

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

class CausalGraphWrapper(nn.Module):
    """
    因果图包装器 - 灵活适配多数据源，利用现有stat部分
    """
    def __init__(self, base_model, input_size_list, data_type_list, 
                 lambda_s=0.01, gumbel_tau=1.0, ref_type="stat"):
        super().__init__()
        self.base_model = base_model
        self.input_size_list = input_size_list
        self.data_type_list = data_type_list
        self.lambda_s = lambda_s
        self.gumbel_tau = gumbel_tau
        self.ref_type = ref_type  # "stat", "zero", "mean"
        
        # 为每个数据源创建可学习的因果图参数
        self.graph_params = nn.ParameterList()
        for i, (input_size, data_type) in enumerate(zip(input_size_list, data_type_list)):
            # 使用随机初始化而不是全零初始化
            # 使用小的负值初始化，这样sigmoid后接近0，有利于稀疏性
            init_values = torch.randn(input_size) * 0.1 - 2.0  # 均值-2，标准差0.1
            self.graph_params.append(nn.Parameter(init_values))
        
        # 存储数据源信息
        self.n_sources = len(input_size_list)
        self.source_info = []
        for i, (input_size, data_type) in enumerate(zip(input_size_list, data_type_list)):
            self.source_info.append({
                'size': input_size,
                'type': data_type,
                'start_idx': sum(input_size_list[:i]),
                'end_idx': sum(input_size_list[:i+1])
            })
        
    def gumbel_sample(self, theta, tau=1.0):
        """Gumbel-Softmax采样 - 单样本版本"""
        prob = torch.sigmoid(theta)
        logits = torch.stack([prob, 1-prob], dim=-1)
        
        # Gumbel噪声
        gumbel_noise = -torch.log(-torch.log(torch.rand_like(logits) + 1e-20) + 1e-20)
        logits_with_noise = logits + gumbel_noise
        
        # Softmax采样
        samples = F.softmax(logits_with_noise / tau, dim=-1)[:, 0]
        return samples, prob
    
    def causal_masking_with_stat(self, x, mask, stat_values, ref_type="stat"):
        """
        使用stat值进行因果掩码
        x: 输入特征 [seq_len, n_features] 或 [n_features]
        mask: 掩码 [n_features]
        stat_values: 统计值 [n_features, 2] (mean, std)
        """
        if ref_type == "stat":
            # 使用统计值作为参考，确保在同一个设备上
            stat_values = stat_values.to(x.device)
            ref_val = stat_values[:, 0]  # 使用均值
        elif ref_type == "zero":
            ref_val = torch.zeros_like(x)
        elif ref_type == "mean":
            ref_val = torch.mean(x, dim=0, keepdim=True)
        
        # 应用掩码
        if len(x.shape) == 2:  # 动态特征 [seq_len, n_features]
            mask_expanded = mask.unsqueeze(0).expand(x.size(0), -1)
            ref_val_expanded = ref_val.unsqueeze(0).expand(x.size(0), -1)
            x_masked = x * mask_expanded + ref_val_expanded * (1 - mask_expanded)
        else:  # 静态特征 [n_features]
            x_masked = x * mask + ref_val * (1 - mask)
        
        return x_masked
    
    def forward(self, x_list, stat_values=None, use_causal=True):
        """
        前向传播 - 灵活适配多数据源
        x_list: 输入列表，每个元素对应一个数据源
        stat_values: 统计值列表，按顺序对应每个数据源
        use_causal: 是否使用因果掩码
        """
        if not use_causal or stat_values is None:
            # 直接使用原始模型
            return self.base_model(x_list)
        
        x_masked_list = []
        
        # 为每个数据源应用因果掩码
        for i, (x, stat_vals) in enumerate(zip(x_list, stat_values)):
            # 采样因果掩码
            mask, _ = self.gumbel_sample(self.graph_params[i], self.gumbel_tau)
            
            # 应用因果掩码 - 直接使用对应的统计值
            x_masked = self.causal_masking_with_stat(
                x, mask, stat_vals, self.ref_type
            )
            x_masked_list.append(x_masked)
        
        # 使用掩码后的数据通过基础模型
        return self.base_model(x_masked_list)
    
    def causal_loss(self, y_pred, y_true):
        """因果损失函数 - 多数据源版本"""
        # 数据预测损失
        if y_pred.size(-1) == 1:  # 二分类
            # 确保 y_pred 和 y_true 的维度匹配
            y_pred_squeezed = y_pred.squeeze()
            y_true_squeezed = y_true.squeeze()
            data_loss = F.binary_cross_entropy(y_pred_squeezed, y_true_squeezed.float())
        else:  # 多分类
            data_loss = F.cross_entropy(y_pred, y_true.long())
        
        # 稀疏性损失 - 对所有数据源的图参数求和
        sparsity_loss = 0
        for graph_param in self.graph_params:
            sparsity_loss += torch.norm(graph_param, p=1)
        
        # 总损失
        total_loss = data_loss + self.lambda_s * sparsity_loss
        
        return total_loss, data_loss, sparsity_loss
    
    def get_graph_weights(self):
        """获取所有数据源的因果图权重"""
        weights = {}
        for i, (source_info, graph_param) in enumerate(zip(self.source_info, self.graph_params)):
            weights[f"source_{i}_{source_info['type']}"] = torch.sigmoid(graph_param).detach().cpu().numpy()
        return weights
    
    def update_training_params(self, lambda_s=None, gumbel_tau=None):
        """更新训练参数"""
        if lambda_s is not None:
            self.lambda_s = lambda_s
        if gumbel_tau is not None:
            self.gumbel_tau = gumbel_tau
    
    def freeze_graph(self):
        """冻结因果图参数"""
        for param in self.graph_params:
            param.requires_grad = False
        print("因果图参数已冻结")

MODEL_LIST = {"mlp":MLP, "gru": GRU,
                "bigru":  BiGRU,
                "biattgru" : BiGRUWithAttention,
                "lstm": LSTM,
                "bilstm" : BiLSTM, 
                "biattlstm" : BiLSTMWithAttention}

if __name__ == "__main__":

    from model import *
    from tqdm import tqdm
    import numpy as np

    x_list = [torch.randn(1, 4, 20)]
    m_list = [torch.randint(0, 2, (1, 4, 20))]
    t_list = [torch.arange(0, 4).reshape(1, -1, 1)]

    input_size_list = [20]
    hidden_size_list = [128]
    output_size_list = [1, 1]
    type_list = ["cat","num"]
    model_list = ["biattlstm"]

    model = PredModel(input_size_list, hidden_size_list, model_list, output_size_list, type_list)

    yhat = model(x_list)

    # print("--")