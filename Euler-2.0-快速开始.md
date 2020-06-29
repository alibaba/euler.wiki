本章的章节安排如下：

* [数据准备](#数据准备)

* [模型训练](#模型训练)

* [模型评估](#模型评估)

* [Embedding导出](#Embedding导出)

* [KNN近邻检索](#KNN近邻检索)



在项目的根目录下的example中有多种图模型的算法实现，下面我们以算法graphsage，数据集cora为例子介绍如何快速上手euler.

## 数据准备

在训练模型之前，我们需要准备符合euler2.0格式的数据(详见[Euler-2.0 数据准备](https://github.com/alibaba/euler/wiki/Euler-2.0-%E6%95%B0%E6%8D%AE%E5%87%86%E5%A4%87))。euler2.0提供了常用的数据集下载和格式转换的python脚本，详见[这里](https://github.com/alibaba/euler/tree/master/tf_euler/python/dataset)。
用户可以通过以下python代码加载数据，以加载cora为例：
```python
import tf_euler
euler_graph = tf_euler.dataset.get_dataset('cora')
euler_graph.load_graph()
```

## 模型训练

> cd examples/graphsage
>
> python run_graphsage.py

## 模型评估

> python run_graphsage.py --run_mode evaluate

## embedding导出

首先运行

> python run_graphsage.py --run_mode infer

之后当前目录的 ckpt/embedding_0.npy 文件就是embedding文件
当前目录的 ckpt/ids_0.npy 文件就是node id文件
读取npy文件的方式
```python
import numpy as np

with open('ckpt/embedding_0.npy', 'rb') as emb_f:
  embedding = np.load(emb_f)  # 每个节点id对应的embedding
with open('ckpt/ids_0.npy', 'rb') as id_f:
  idx = np.load(id_f)  # 所有的节点id
print idx  # 所有的节点id
print embedding  # 每个节点id对应的embedding
```

## KNN近邻检索

* 产生embedding，(由Embedding导出得到)

* 产生你需要查询的向量文件，这里为query.txt， 每个向量一行，向量各维之间以逗号分隔

```
 python knn/knn.py --embedding_file ckpt/embedding_0.npy --id_file ckpt/ids_0.npy --query_file query.txt
```

该命令会产生每个query的top10近邻，结果会输出到一个本地的pickle文件result.pkl, 包含id和距离。