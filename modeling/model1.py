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

class MoEPredModel(nn.Module):
    """
    Mixture of Experts 预测模型
    使用静态特征作为 router 来动态选择和加权多个专家模型
    """
    def __init__(self, static_input_size, dynamic_input_size, 
                 num_experts, expert_hidden_size, 
                 static_hidden_size, router_hidden_size,
                 output_size_list, type_list, expert_model="gru",
                 pred_hidden_size=200):
        """
        Args:
            static_input_size: 静态特征维度
            dynamic_input_size: 动态特征维度（时序特征每个时间步的维度）
            num_experts: 专家数量
            expert_hidden_size: 每个专家模型的隐藏层大小
            static_hidden_size: 静态特征提取器的隐藏层大小
            router_hidden_size: Router 的隐藏层大小
            output_size_list: 输出维度列表
            type_list: 输出类型列表 ["cat", "num"]
            expert_model: 专家模型类型，可选: "gru", "lstm", "bigru", "bilstm", "biattgru", "biattlstm"
            pred_hidden_size: 预测层的隐藏层大小，默认 200
        """
        super().__init__()
        
        # Router: 基于静态特征决定专家权重
        self.router = MLP(static_input_size, router_hidden_size, num_experts)
        
        # Static feature extractor: 提取静态特征
        self.static_extractor = MLP(static_input_size, static_hidden_size, static_hidden_size)
        
        # 从 MODEL_LIST 获取专家模型类
        if expert_model not in MODEL_LIST:
            raise ValueError(f"expert_model must be one of {list(MODEL_LIST.keys())}, got {expert_model}")
        
        expert_class = MODEL_LIST[expert_model]
        
        # K个专家模型
        self.experts = nn.ModuleList([
            expert_class(dynamic_input_size, expert_hidden_size, expert_hidden_size)
            for _ in range(num_experts)
        ])
        
        # 预测层: 基于组合特征进行最终预测
        combined_size = expert_hidden_size + static_hidden_size
        self.pred_module_list = nn.ModuleList()
        for i, output_size in enumerate(output_size_list):
            if type_list[i] == "cat":
                if output_size == 1:
                    self.pred_module_list.append(nn.Sequential(
                        MLP(combined_size, pred_hidden_size, output_size), 
                        nn.Sigmoid()
                    ))
                elif output_size >= 2:
                    self.pred_module_list.append(nn.Sequential(
                        MLP(combined_size, pred_hidden_size, output_size), 
                        nn.Softmax(dim=-1)
                    ))
            elif type_list[i] == "num":
                self.pred_module_list.append(MLP(combined_size, pred_hidden_size, output_size))
        
        self.num_experts = num_experts
        self.static_input_size = static_input_size
        self.dynamic_input_size = dynamic_input_size
        self.expert_hidden_size = expert_hidden_size
        self.static_hidden_size = static_hidden_size
        self.output_size_list = output_size_list
        self.type_list = type_list
        self.expert_model = expert_model
        self.pred_hidden_size = pred_hidden_size

    def forward(self, x_list):
        """
        前向传播 - 逐样本处理（支持变长序列）
        Args:
            x_list: [x_static, x_dynamic_list]
                x_static: [batch_size, static_features]
                x_dynamic_list: list of [seq_len_i, dynamic_features]，长度为 batch_size
                               每个元素的 seq_len_i 可以不同
        Returns:
            output_list: 预测输出列表，每个元素形状为 [batch_size, output_size]
        """
        # 解包输入
        x_static = x_list[0]  # [batch_size, static_features] or [batch_size, 1, static_features]
        x_dynamic_list = x_list[1]  # list of variable-length sequences
        
        # 确保 x_static 是 2D 的 [batch_size, static_features]
        if len(x_static.shape) == 3:
            x_static = x_static.squeeze(1)  # [batch_size, static_features]
        
        batch_size = x_static.size(0)
        
        # 存储所有样本的组合特征
        all_combined_features = []
        
        # 逐样本处理
        for i in range(batch_size):
            # 获取当前样本的静态特征
            x_static_i = x_static[i:i+1]  # [1, static_features]
            
            # 获取当前样本的动态特征
            x_dynamic_i = x_dynamic_list[i]  # [seq_len_i, dynamic_features]
            
            # 添加 batch 维度
            if len(x_dynamic_i.shape) == 2:
                x_dynamic_i = x_dynamic_i.unsqueeze(0)  # [1, seq_len_i, dynamic_features]
            
            # Router: 计算专家权重
            router_logits = self.router(x_static_i)  # [1, num_experts]
            router_weights = F.softmax(router_logits, dim=-1)  # [1, num_experts]
            
            # Static feature extraction: 提取静态特征
            static_features = self.static_extractor(x_static_i)  # [1, static_hidden_size]
            
            # 每个专家处理动态特征
            expert_outputs = []
            for expert in self.experts:
                expert_out = expert(x_dynamic_i)  # [1, expert_hidden_size]
                expert_outputs.append(expert_out)
            
            # 堆叠专家输出: [1, num_experts, expert_hidden_size]
            expert_outputs = torch.stack(expert_outputs, dim=1)
            
            # 使用router权重加权组合专家输出
            router_weights_expanded = router_weights.unsqueeze(-1)  # [1, num_experts, 1]
            moe_output = torch.sum(expert_outputs * router_weights_expanded, dim=1)  # [1, expert_hidden_size]
            
            # 拼接MoE输出和静态特征
            combined_features = torch.cat([moe_output, static_features], dim=-1)  # [1, combined_size]
            all_combined_features.append(combined_features)
        
        # 合并所有样本的组合特征
        all_combined_features = torch.cat(all_combined_features, dim=0)  # [batch_size, combined_size]
        
        # 最终预测
        output_list = []
        for pred_module in self.pred_module_list:
            output = pred_module(all_combined_features)
            output_list.append(output)
        
        return output_list

    def count_parameters(self):
        """统计模型参数数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_router_weights(self, x_static):
        """
        获取给定静态特征的router权重分配
        Args:
            x_static: [batch_size, static_features]
        Returns:
            router_weights: [batch_size, num_experts]
        """
        with torch.no_grad():
            router_logits = self.router(x_static)
            router_weights = F.softmax(router_logits, dim=-1)
        return router_weights

MODEL_LIST = {"mlp":MLP, "gru": GRU,
                "bigru":  BiGRU,
                "biattgru" : BiGRUWithAttention,
                "lstm": LSTM,
                "bilstm" : BiLSTM, 
                "biattlstm" : BiLSTMWithAttention}

if __name__ == "__main__":

    import torch

    # 模型参数设置
    # 模型配置 - 修改为 MoEPredModel 的参数
    static_input_size = 35 + 35 + 45  # 115: x_s + lab + mask_lab
    dynamic_input_size = 72 + 71      # 143: vit + mask_vit
    expert_hidden_size = 128           # 专家隐藏层大小
    static_hidden_size = 64           # 静态特征提取器隐藏层大小
    router_hidden_size = 32           # Router 隐藏层大小
    output_size_list = [1]             # 输出维度
    type_list = ["cat"]                # 输出类型
    expert_model = "lstm"              # 专家模型类型
    pred_hidden_size = 128  

    batch_size = 2  # 只需要做参数量统计，batch_size不影响
    seq_lengths = [6, 8]

    # 数据放到 GPU 上
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"当前设备: {device}")
    print("="*60)
    print("统计 MoEPredModel 参数量（不同专家数量）")
    print("="*60)
    print(f"模型配置:")
    print(f"static_input_size = {static_input_size}")
    print(f"dynamic_input_size = {dynamic_input_size}")
    print(f"expert_hidden_size = {expert_hidden_size}")
    print(f"static_hidden_size = {static_hidden_size}")
    print(f"router_hidden_size = {router_hidden_size}")
    print(f"pred_hidden_size = {pred_hidden_size}")
    print(f"expert_model = {expert_model}")
    print()

    for num_experts in [1, 2, 3, 4, 5]:
        # 随机生成输入（并上GPU）
        x_static = torch.randn(batch_size, static_input_size).to(device)
        x_dynamic_list = []
        for seq_len in seq_lengths:
            x_dynamic_list.append(torch.randn(seq_len, dynamic_input_size).to(device))
        x_list_moe = [x_static, x_dynamic_list]

        # 构造模型（上GPU）
        moe_model = MoEPredModel(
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
        ).to(device)
        n_params = moe_model.count_parameters()

        print(f"专家数量: {num_experts} -> 模型参数数量: {n_params:,}")

    print("="*60)
    print("参数量统计完毕！")
    print("="*60)
