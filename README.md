# WindGird 模型仓库

本仓库存放 WindGird Plus 的 Availtr 检测模型权重与训练检查点。

## 文件说明

- `availtr_v3.2_ultra.onnx` / `availtr_v3.2_ultra_int8.pt`：V3.2-Ultra 主模型（ONNX 推理模型 / INT8 检查点）
- `availtr_v3.2_ultra_best.pt`：V3.2-Ultra 训练最佳权重
- `availtr_v3.1_ultra.onnx` / `availtr_v3.1_ultra_int8.pt`：V3.1-Ultra 备用模型（ONNX 推理模型 / INT8 检查点）
- `availtr_v3.1_ultra_best.pt`：V3.1-Ultra 训练最佳权重
- `last.pt`：最后一次训练检查点

## SHA256

```
5199f0e376e2439a9976cd6551502b80c22033273ab15ae3952968c6512dcd9d  availtr_v3.1_ultra_best.pt
7fbde8ceb4667dbe4289be210fa3bf56d2503c065e021a20415ae1ebc453489c  availtr_v3.1_ultra_int8.pt
b4de85f38b9e7dde51a1d3a4afbd0ec3d4c8b96aebc173779387b3ace9a537ff  availtr_v3.1_ultra.onnx
91f6ccc4398920abac716049121ea25e711f972b83a82557359e5830b01572b4  availtr_v3.2_ultra_best.pt
8662c9a25e1bc73c5ef05057de9f6d4f1bd40d35101ea6d26d38d3695d3a4a52  availtr_v3.2_ultra_int8.pt
6d4ba856cef6b6073828478ac527d661fbcf933a6f1df3b99ef801ea50ac46bc  availtr_v3.2_ultra.onnx
8d36f64751eb9c991acd1dd26f190ce9c716971b7e68490af057fff1a6e6ad28  last.pt
```

