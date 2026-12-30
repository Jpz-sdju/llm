# CE 向 logits 的求导

（知乎：文字直接贴；公式复制各代码块内的 LaTeX，插入公式时不要带 `$$`。）

CE来自于probs矩阵，也就是logits经过softmax之后的概率；每个CE还要乘上权重 $1/N$。

（下面用 $l$ 表示 logits，避免知乎对长单词识别失败。）

```
CE_i=-\ln(q_{i,y_i})
```

这里的 $q_{i,y_i}$ 是对应行、正确 token 那一维的概率；$q$ 又来自于对该行 logits 做 softmax：

```
q_{i,j}=\frac{e^{l_{i,j}}}{\sum_{k}e^{l_{i,k}}}
```

我们直接对 CE 关于 logits 求导，把 $1/N$ 乘进去：

```
\frac{\partial L}{\partial l_{i,j}}=\frac{1}{N}\cdot\frac{\partial}{\partial l_{i,j}}\left(-\ln\frac{e^{l_{i,y_i}}}{\sum_{k}e^{l_{i,k}}}\right)
```

这里 $e^{l_{i,y_i}}$ 表示：CE 公式里正确 token 对应那一维 **logit** 取指数，不是把概率再拿去当指数。分母 $\sum_{k}e^{l_{i,k}}$ 是词表上所有 $e^{\mathrm{logit}}$ 的总和，**一般不等于 1**；和为 1 的是 softmax 之后的概率。

举例：词表大小 $V=16$，正确的下一个 token 的 tokenid $=12$；比如我现在预测 tokenid $=12$ 的概率是 $0.4$。那么这表示

```
\frac{e^{l_{i,12}}}{\sum_{k}e^{l_{i,k}}}=0.4
```

也就是正确类概率 $q=0.4$，**不是** $e^{0.4}$，分母也**不是** 1。

这个公式我们可以化简为：

```
\frac{\partial L}{\partial l_{i,j}}=\frac{1}{N}(q_{i,j}-I_{j=y_i})
```

其中正确类时 $I_{j=y_i}=1$，否则为 $0$。

---

## 备用（若 `\ln` 不认，整段公式改用 `\log`）

```
CE_i=-\log(q_{i,y_i})
```

```
\frac{\partial L}{\partial l_{i,j}}=\frac{1}{N}\cdot\frac{\partial}{\partial l_{i,j}}\left(-\log\frac{e^{l_{i,y_i}}}{\sum_{k}e^{l_{i,k}}}\right)
```
