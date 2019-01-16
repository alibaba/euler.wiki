ScalableGCN是一种由阿里妈妈提出的在大规模图上加速Mini-batch GCN训练速度方法。在Mini-batch GCN中，需要投入的计算力与GCN的层数成指数关系。并且，下层模型的训练频率显著的高于上层。ScalableGCN利用前向计算和反向计算的Cache，在mini-batch之间共享中间层表示的计算结果，同时维护每个顶点上的异步梯度更新的通路。达到在与GCN层数成线性的时间训练GCN模型的目的。

我们以GraphSage作为对照，在两个数据集，PPI和Reddit上验证ScalableGCN的效果。其中，我们以累加的方式累积顶点cache的梯度。对每层的卷积操作，我们采样10个顶点。所有的实验均使用512的batch size训练20个epoch。在评估阶段，两个算法均使用GraphSage的方法进行inference。

以下是两个算法在两个数据集上的效果：

PPI:

| 层数 | 算法        | Micro-F1 |
| ---- | ----------- | -------- |
| 1层  | GraphSAGE   | 0.47196  |
| 2层  | GraphSAGE   | 0.58476  |
| 2层  | ScalableGCN | 0.57746  |
| 3层  | GraphSAGE   | 0.63796  |
| 3层  | ScalableGCN | 0.63402  |

Reddit:

| 层数 | 算法        | Micro-F1 |
| ---- | ----------- | -------- |
| 1层  | GraphSAGE   | 0.91722  |
| 2层  | GraphSAGE   | 0.94150  |
| 2层  | ScalableGCN | 0.93843  |
| 3层  | GraphSAGE   | 0.94816  |
| 3层  | ScalableGCN | 0.94331  |

在8核的机器上运行以上两个算法训练Reddit数据集（23万顶点），每个mini-batch所需的运行时间如下：

| 每mini-batch时间 / 秒 |             |       |
| --------------------- | ----------- | ----- |
| 1层                   | GraphSAGE   | 0.013 |
| 2层                   | GraphSAGE   | 0.120 |
| 2层                   | ScalableGCN | 0.026 |
| 3层                   | GraphSAGE   | 1.119 |
| 3层                   | ScalableGCN | 0.035 |