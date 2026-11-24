# ACE 数据来源与署名

**数据标题**：Data Corpus for the IEEE-AASP Challenge on the Acoustic Characterization of Environments (ACE)。

**作者**：James Eaton、Nikolay D. Gaubitch、Alastair H. Moore、Patrick A. Naylor。

**来源**：[官方 Zenodo 记录](https://zenodo.org/records/6257551)，
DOI：[10.5281/zenodo.6257551](https://doi.org/10.5281/zenodo.6257551)。

**许可**：[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)。
官方 [API 元数据](https://zenodo.org/api/records/6257551)的 `metadata.license.id` 为 `cc-by-4.0`。
许可全文见同目录 [CC-BY-4.0.txt](CC-BY-4.0.txt)。

**使用与修改**：EARS-Reverb 测试配方使用 ACE 房间脉冲响应，按配方选择通道、
裁剪直达声之前的部分、调整增益并与 EARS 语音卷积；本 benchmark 分发的是
转换到 16 kHz 的完整混响测试语句及配对 clean。MD 数据集另提供 125 个处理后的 ACE RIR，
通道、重采样、截尾及峰值处理说明见 [MD 数据集许可](../dataset/MultiDistortion_evalset/DATA_LICENSES.md)。
EARS 语音与 EARS benchmark 的 CC BY-NC 4.0 条件仍适用，见
[DATA_LICENSES.md](../DATA_LICENSES.md)。

使用 ACE 材料还应引用：J. Eaton, N. D. Gaubitch, A. H. Moore, and P. A. Naylor,
“Estimation of room acoustic parameters: The ACE Challenge,”
*IEEE/ACM Transactions on Audio, Speech, and Language Processing*,
vol. 24, no. 10, pp. 1681–1693, October 2016。

保留作者署名、来源及许可链接，不暗示原作者认可本 benchmark 或参与评测的模型。
