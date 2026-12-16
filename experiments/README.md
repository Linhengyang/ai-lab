# research experiments

开发期间，将阶段性结果（实验和效果分析相关代码）写到合适的位置，比如
    * 实验代码写入 experiments/  
    * 测试代码写入 tests/  
    * 效果分析写入 benchmarks/  

开发过程中，完整实现写到合适的位置，比如  
    * 模型结构写入aiml/  
    * 训练相关的高级基建写入training/  
    * 推理相关的高级基建写入inference/  
    * 最底层的可复用基本构建写入native/  
    * 二进制编译产品写入build/  
    * py package bindings写入ext/  
    * 独立脚本写入scripts/  
    * 外部工具代码和产品写入tools/  

部署期间将完整项目写到合适的位置，比如
    * 完整的应用项目(关注任务、实际问题)写入applications/  
    * 端到端的流程项目(关注模型、论文)写入implementations/  
    * 总结性文档写到docs/


experiments 是算法/模型开发最初始的阶段，充分验证有效性和可行性  
核心职责: 探索、假设验证、消融研究  
回答的问题: 这个想法是否有效？