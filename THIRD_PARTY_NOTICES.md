# Third-Party Components and License Notices

English · [简体中文](#第三方组件与许可声明)

UniFE includes project-owned material and independent third-party components. Each third-party component retains its original license. Upstream copyrights and licenses continue to apply when components are placed in the same directory, converted to another storage format, or made available for download.

## Weight Files and License Scope

| File | Contents and source | Applicable license |
| --- | --- | --- |
| `weights/model.safetensors` | UniFE main model parameters | — |
| `weights/extractor.safetensors` | Project-trained parameters for STFT/Conformer, projection, and feature fusion, with WavLM parameters provided separately | — |
| `weights/wavlm.safetensors` | Microsoft WavLM-Base-Plus pretrained parameters, distributed separately | CC BY-SA 3.0, as linked from the official model card. See below. |
| `weights/codec.safetensors` | HCodec-1.0 decoder and acoustic and semantic codebooks | Apache-2.0 |

The files are split to clarify their contents and applicable licenses. The legal independence of the works depends on factors beyond file boundaries. The project license covers only material the publisher is authorized to license. Third-party adaptations remain subject to the applicable upstream terms.

### WavLM-Base-Plus

- The bundled parameters come from revision `4c66d4806a428f2e922ccfa1a962776e232d487b` of [microsoft/wavlm-base-plus](https://huggingface.co/microsoft/wavlm-base-plus).
- Credit goes to Microsoft, Sanyuan Chen, Chengyi Wang, and the other WavLM authors. [WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing](https://arxiv.org/abs/2110.13900)
- The License link in the [official model card for this revision](https://huggingface.co/microsoft/wavlm-base-plus/blob/4c66d4806a428f2e922ccfa1a962776e232d487b/README.md) points to the [Microsoft UniSpeech LICENSE](https://github.com/microsoft/UniSpeech/blob/main/LICENSE), which contains **CC BY-SA 3.0 Unported**. UniFE follows this licensing guidance for the parameters. The Microsoft WavLM implementation code has its own MIT license. [Full text of CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/legalcode.en)
- The parameters were extracted from the fused feature weights, stripped of the `wavlm_extractor.wavlm.` prefix, and saved as safetensors. The conversion preserves the original FP32 values and involves neither quantization nor fine-tuning. The loader restores the module prefix.
- Preserve the source, attribution, license, and applicable modification notices when using, copying, or redistributing WavLM. Follow the ShareAlike terms for applicable adaptations and preserve the upstream permissions, including commercial use. The upstream rights holders retain licensing authority for this material.
- Inference uses the Transformers implementation of WavLM. The Microsoft UniLM/WavLM implementation code is distributed separately. The guidance above applies to the parameters included in UniFE.

### HCodec

- The parameters come from the upstream `weights_small_data_20wh.pt` checkpoint at model repository revision `71541fdcf2bce1e7ade1568d93476a76eda3c495`. [QuarkAudio/QuarkAudio-HCodec](https://huggingface.co/QuarkAudio/QuarkAudio-HCodec) · [HCodec-1.0 source code in alibaba/unified-audio](https://github.com/alibaba/unified-audio/tree/c4004e217ddf7c514f72ea22f2d0fbf43f02ae90/QuarkAudio-HCodec/HCodec-1.0)
- HCodec is licensed under **Apache License 2.0**. HCodec and its original contributors retain their respective rights. [Full text of Apache-2.0](#apache-20)
- The converted checkpoint retains the decoder and both acoustic and semantic codebooks. The conversion stacks each stream’s four layers into its corresponding tensor, `acoustic_codebooks` or `semantic_codebooks`, and saves them as safetensors. The conversion removes the encoder and training state and preserves the retained parameter values.
- `unife/codec.py` wraps codebook lookup and decoding. `unife/_codec/` contains the modules needed for decoding. It uses package-relative imports and omits unused encoding, training, output-head, and MoE paths. The licenses of the third-party components listed below continue to apply.

## Third-Party Code, Attribution, and Modifications

| Component and location in this package | Source and copyright | License and modifications |
| --- | --- | --- |
| HCodec decoder, including `unife/_codec/decoder.py` | HCodec-1.0 and its original contributors | Apache-2.0. Retains the code needed for inference and simplifies imports. |
| `ConvNeXtBlock` in `unife/_codec/conv.py` | Copyright (c) Meta Platforms, Inc. and affiliates. [facebookresearch/ConvNeXt](https://github.com/facebookresearch/ConvNeXt) | The one-dimensional audio adaptation is carried over from HCodec. [MIT](#mit) |
| `ISTFT` and `ISTFTHead` in `unife/_codec/spectral.py` and `unife/_codec/heads.py` | Copyright (c) 2023 Charactr Inc. [gemelo-ai/vocos](https://github.com/gemelo-ai/vocos) | Carried over from HCodec, with unused transforms, other output heads, and base-class wrappers removed. [MIT](#mit) |
| RoPE-related code in `unife/_codec/transformer.py` | Copyright 2024 The HuggingFace Team. All rights reserved. [Hugging Face Transformers](https://github.com/huggingface/transformers) | Refactors the non-causal Transformer and removes unused MoE branches. [Apache-2.0](#apache-20) |
| Transformers model and feature implementations called from `unife/model.py` and `unife/features.py` | Hugging Face Transformers and contributors | Apache-2.0. The networks are constructed from configuration. The main Transformer is initialized without pretrained language model weights, and WavLM parameters are loaded separately. |

Redistribution of the third-party material above must retain the applicable copyright, license, and NOTICE text and identify modifications. The upstream terms continue to apply to that material.

This file records the sources, copyrights, modifications, and applicable licenses of the bundled third-party components. The full Apache-2.0 and MIT texts are included below. The official link in the WavLM section provides the full CC BY-SA 3.0 terms. The component entries above identify which license applies to each component.

## External Software Dependencies

PyTorch, torchaudio, Transformers, safetensors, NumPy, and SoundFile are installed through pip. Version requirements are listed in `pyproject.toml`. These dependencies are distributed separately under their upstream terms. Refer to the LICENSE and NOTICE files from the upstream projects and installed distributions for the complete terms. If you distribute a runtime environment or binaries separately, retain the applicable notices for the versions you distribute.

## Included Third-Party License Texts

- The Apache License 2.0 applies to the Apache-licensed components identified above, including HCodec and Transformers/RoPE. The Hugging Face copyright notices alongside the license text apply to Transformers. Attribution for HCodec and the other components appears above. [Apache License 2.0 and copyright notices](#apache-20)
- Each MIT copyright notice applies to its respective upstream component. The notices below list ConvNeXt, Vocos, and Latent Diffusion, a candidate source for residual modules, and reproduces their common MIT license text. [MIT License and copyright notices](#mit)

---

# 第三方组件与许可声明

UniFE 包含项目自有部分及独立的第三方组件。第三方部分保留其原许可。将组件放在同一目录、转换存储格式或提供下载，均不改变上游版权及许可。

## 权重文件与授权边界

| 文件 | 内容与来源 | 适用许可 |
| --- | --- | --- |
| `weights/model.safetensors` | UniFE 主模型参数 | — |
| `weights/extractor.safetensors` | STFT/Conformer、投影及特征融合等自有训练参数；不含 WavLM 参数 | — |
| `weights/wavlm.safetensors` | Microsoft WavLM-Base-Plus 预训练参数，单独提供 | 官方模型卡的 License 链接所指 CC BY-SA 3.0，详见下文 |
| `weights/codec.safetensors` | HCodec-1.0 解码器及声学、语义码本 | Apache-2.0 |

拆分用于明确文件组成及许可范围，不单凭文件边界认定作品之间的法律独立性。项目许可仅覆盖发布方有权授权的部分；若某部分属于第三方改编物，其上游适用条件仍须遵守。

### WavLM-Base-Plus

- 来源：[microsoft/wavlm-base-plus](https://huggingface.co/microsoft/wavlm-base-plus)，随包参数对应修订 `4c66d4806a428f2e922ccfa1a962776e232d487b`。
- 署名：Microsoft；Sanyuan Chen、Chengyi Wang 等 WavLM 作者。研究出处：[WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing](https://arxiv.org/abs/2110.13900)。
- 许可依据：[该修订的官方模型卡](https://huggingface.co/microsoft/wavlm-base-plus/blob/4c66d4806a428f2e922ccfa1a962776e232d487b/README.md)的 License 链接指向 [Microsoft UniSpeech LICENSE](https://github.com/microsoft/UniSpeech/blob/main/LICENSE)，内容为 **CC BY-SA 3.0 Unported**；许可全文见 [CC BY-SA 3.0 许可全文](https://creativecommons.org/licenses/by-sa/3.0/legalcode.en)。本包按此官方指引标识参数许可，不将 WavLM 实现代码的 MIT 许可直接套用于参数。
- 参数仅从融合特征权重中分离，去除 `wavlm_extractor.wavlm.` 包装前缀，转存为 safetensors；保留 FP32 参数数值，不量化、不微调。加载时恢复模块前缀。
- 使用、复制和再分发 WavLM 时保留来源、署名、许可及适用修改说明；适用的改编物遵守 ShareAlike 条件。不得对该上游部分另加非商业限制，也不宣称由本项目重新授权。
- 推理使用 Transformers 的 WavLM 实现；本包不包含 Microsoft UniLM/WavLM 的实现代码，其代码许可不能替代上述参数许可指引。

### HCodec

- 来源：[QuarkAudio/QuarkAudio-HCodec](https://huggingface.co/QuarkAudio/QuarkAudio-HCodec)及 [alibaba/unified-audio 的 HCodec-1.0 源码](https://github.com/alibaba/unified-audio/tree/c4004e217ddf7c514f72ea22f2d0fbf43f02ae90/QuarkAudio-HCodec/HCodec-1.0)。参数来自官方 `weights_small_data_20wh.pt`，模型仓库修订 `71541fdcf2bce1e7ade1568d93476a76eda3c495`。
- 许可：**Apache License 2.0**，全文见 [本文 Apache-2.0 许可全文](#apache-20)。HCodec 及原贡献者保留各自权利。
- 参数整理：保留解码器及声学、语义两路码本，将每路四层码本堆叠为 `acoustic_codebooks`、`semantic_codebooks`，转换为 safetensors；移除编码器及训练状态，保留参数数值。
- 代码整理：`unife/codec.py` 提供码本查表和解码包装；`unife/_codec/` 保留解码所需模块，精简未使用的编码、训练、输出头及 MoE 路径，改用包内导入。下表列出的嵌套第三方许可继续适用。

## 第三方代码、署名与修改

| 组件及本包位置 | 来源与版权 | 许可及本包修改 |
| --- | --- | --- |
| HCodec 解码网络，`unife/_codec/decoder.py` 等 | 上述 HCodec-1.0 项目及原贡献者 | Apache-2.0；保留推理所需部分并精简导入 |
| `ConvNeXtBlock`，`unife/_codec/conv.py` | [facebookresearch/ConvNeXt](https://github.com/facebookresearch/ConvNeXt)；Copyright (c) Meta Platforms, Inc. and affiliates. | [MIT](#mit)；经 HCodec 保留的一维音频改编 |
| `ISTFT`、`ISTFTHead`，`unife/_codec/spectral.py`、`heads.py` | [gemelo-ai/vocos](https://github.com/gemelo-ai/vocos)；Copyright (c) 2023 Charactr Inc. | [MIT](#mit)；经 HCodec 保留，移除未用变换、其他输出头和基类包装 |
| RoPE 相关片段，`unife/_codec/transformer.py` | [Hugging Face Transformers](https://github.com/huggingface/transformers)；Copyright 2024 The HuggingFace Team. All rights reserved. | [Apache-2.0](#apache-20)；整理非因果 Transformer，移除未用 MoE 分支 |
| Transformers 模型与特征实现，`unife/model.py`、`features.py` 的库调用 | Hugging Face Transformers 及贡献者 | Apache-2.0；通过配置构建网络，主 Transformer 不加载语言模型预训练参数，WavLM 参数独立加载 |

分发上述第三方材料时须保留适用的版权、许可及 NOTICE，并标明修改。项目自有许可不替代这些上游条款。

本文件集中保留随包第三方组件的来源、版权、修改说明和适用许可。Apache-2.0 与 MIT 全文见下方；WavLM 的 CC BY-SA 3.0 按上述官方许可链接提供，组件与许可的对应关系以上文为准。

## 外部软件依赖

PyTorch、torchaudio、Transformers、safetensors、NumPy 和 SoundFile 通过 pip 安装，版本见 `pyproject.toml`。本包不附带其完整安装包，也不对其重新授权；各依赖完整条款以其上游及所安装发行包的 LICENSE、NOTICE 等文件为准。另行分发运行环境或二进制时，应保留实际分发版本的适用声明。

## 随包第三方许可文本

### Apache-2.0

适用于上文列出的 HCodec、Transformers/RoPE 等 Apache-2.0 部分。
以下上游版权声明适用于 Transformers，HCodec 等其他组件的归属见上文：

```text
Copyright 2018- The Hugging Face team. All rights reserved.
Copyright 2024 The HuggingFace Team. All rights reserved.
```

```text
                                 Apache License
                           Version 2.0, January 2004
                        http://www.apache.org/licenses/

   TERMS AND CONDITIONS FOR USE, REPRODUCTION, AND DISTRIBUTION

   1. Definitions.

      "License" shall mean the terms and conditions for use, reproduction,
      and distribution as defined by Sections 1 through 9 of this document.

      "Licensor" shall mean the copyright owner or entity authorized by
      the copyright owner that is granting the License.

      "Legal Entity" shall mean the union of the acting entity and all
      other entities that control, are controlled by, or are under common
      control with that entity. For the purposes of this definition,
      "control" means (i) the power, direct or indirect, to cause the
      direction or management of such entity, whether by contract or
      otherwise, or (ii) ownership of fifty percent (50%) or more of the
      outstanding shares, or (iii) beneficial ownership of such entity.

      "You" (or "Your") shall mean an individual or Legal Entity
      exercising permissions granted by this License.

      "Source" form shall mean the preferred form for making modifications,
      including but not limited to software source code, documentation
      source, and configuration files.

      "Object" form shall mean any form resulting from mechanical
      transformation or translation of a Source form, including but
      not limited to compiled object code, generated documentation,
      and conversions to other media types.

      "Work" shall mean the work of authorship, whether in Source or
      Object form, made available under the License, as indicated by a
      copyright notice that is included in or attached to the work
      (an example is provided in the Appendix below).

      "Derivative Works" shall mean any work, whether in Source or Object
      form, that is based on (or derived from) the Work and for which the
      editorial revisions, annotations, elaborations, or other modifications
      represent, as a whole, an original work of authorship. For the purposes
      of this License, Derivative Works shall not include works that remain
      separable from, or merely link (or bind by name) to the interfaces of,
      the Work and Derivative Works thereof.

      "Contribution" shall mean any work of authorship, including
      the original version of the Work and any modifications or additions
      to that Work or Derivative Works thereof, that is intentionally
      submitted to Licensor for inclusion in the Work by the copyright owner
      or by an individual or Legal Entity authorized to submit on behalf of
      the copyright owner. For the purposes of this definition, "submitted"
      means any form of electronic, verbal, or written communication sent
      to the Licensor or its representatives, including but not limited to
      communication on electronic mailing lists, source code control systems,
      and issue tracking systems that are managed by, or on behalf of, the
      Licensor for the purpose of discussing and improving the Work, but
      excluding communication that is conspicuously marked or otherwise
      designated in writing by the copyright owner as "Not a Contribution."

      "Contributor" shall mean Licensor and any individual or Legal Entity
      on behalf of whom a Contribution has been received by Licensor and
      subsequently incorporated within the Work.

   2. Grant of Copyright License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      copyright license to reproduce, prepare Derivative Works of,
      publicly display, publicly perform, sublicense, and distribute the
      Work and such Derivative Works in Source or Object form.

   3. Grant of Patent License. Subject to the terms and conditions of
      this License, each Contributor hereby grants to You a perpetual,
      worldwide, non-exclusive, no-charge, royalty-free, irrevocable
      (except as stated in this section) patent license to make, have made,
      use, offer to sell, sell, import, and otherwise transfer the Work,
      where such license applies only to those patent claims licensable
      by such Contributor that are necessarily infringed by their
      Contribution(s) alone or by combination of their Contribution(s)
      with the Work to which such Contribution(s) was submitted. If You
      institute patent litigation against any entity (including a
      cross-claim or counterclaim in a lawsuit) alleging that the Work
      or a Contribution incorporated within the Work constitutes direct
      or contributory patent infringement, then any patent licenses
      granted to You under this License for that Work shall terminate
      as of the date such litigation is filed.

   4. Redistribution. You may reproduce and distribute copies of the
      Work or Derivative Works thereof in any medium, with or without
      modifications, and in Source or Object form, provided that You
      meet the following conditions:

      (a) You must give any other recipients of the Work or
          Derivative Works a copy of this License; and

      (b) You must cause any modified files to carry prominent notices
          stating that You changed the files; and

      (c) You must retain, in the Source form of any Derivative Works
          that You distribute, all copyright, patent, trademark, and
          attribution notices from the Source form of the Work,
          excluding those notices that do not pertain to any part of
          the Derivative Works; and

      (d) If the Work includes a "NOTICE" text file as part of its
          distribution, then any Derivative Works that You distribute must
          include a readable copy of the attribution notices contained
          within such NOTICE file, excluding those notices that do not
          pertain to any part of the Derivative Works, in at least one
          of the following places: within a NOTICE text file distributed
          as part of the Derivative Works; within the Source form or
          documentation, if provided along with the Derivative Works; or,
          within a display generated by the Derivative Works, if and
          wherever such third-party notices normally appear. The contents
          of the NOTICE file are for informational purposes only and
          do not modify the License. You may add Your own attribution
          notices within Derivative Works that You distribute, alongside
          or as an addendum to the NOTICE text from the Work, provided
          that such additional attribution notices cannot be construed
          as modifying the License.

      You may add Your own copyright statement to Your modifications and
      may provide additional or different license terms and conditions
      for use, reproduction, or distribution of Your modifications, or
      for any such Derivative Works as a whole, provided Your use,
      reproduction, and distribution of the Work otherwise complies with
      the conditions stated in this License.

   5. Submission of Contributions. Unless You explicitly state otherwise,
      any Contribution intentionally submitted for inclusion in the Work
      by You to the Licensor shall be under the terms and conditions of
      this License, without any additional terms or conditions.
      Notwithstanding the above, nothing herein shall supersede or modify
      the terms of any separate license agreement you may have executed
      with Licensor regarding such Contributions.

   6. Trademarks. This License does not grant permission to use the trade
      names, trademarks, service marks, or product names of the Licensor,
      except as required for reasonable and customary use in describing the
      origin of the Work and reproducing the content of the NOTICE file.

   7. Disclaimer of Warranty. Unless required by applicable law or
      agreed to in writing, Licensor provides the Work (and each
      Contributor provides its Contributions) on an "AS IS" BASIS,
      WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or
      implied, including, without limitation, any warranties or conditions
      of TITLE, NON-INFRINGEMENT, MERCHANTABILITY, or FITNESS FOR A
      PARTICULAR PURPOSE. You are solely responsible for determining the
      appropriateness of using or redistributing the Work and assume any
      risks associated with Your exercise of permissions under this License.

   8. Limitation of Liability. In no event and under no legal theory,
      whether in tort (including negligence), contract, or otherwise,
      unless required by applicable law (such as deliberate and grossly
      negligent acts) or agreed to in writing, shall any Contributor be
      liable to You for damages, including any direct, indirect, special,
      incidental, or consequential damages of any character arising as a
      result of this License or out of the use or inability to use the
      Work (including but not limited to damages for loss of goodwill,
      work stoppage, computer failure or malfunction, or any and all
      other commercial damages or losses), even if such Contributor
      has been advised of the possibility of such damages.

   9. Accepting Warranty or Additional Liability. While redistributing
      the Work or Derivative Works thereof, You may choose to offer,
      and charge a fee for, acceptance of support, warranty, indemnity,
      or other liability obligations and/or rights consistent with this
      License. However, in accepting such obligations, You may act only
      on Your own behalf and on Your sole responsibility, not on behalf
      of any other Contributor, and only if You agree to indemnify,
      defend, and hold each Contributor harmless for any liability
      incurred by, or claims asserted against, such Contributor by reason
      of your accepting any such warranty or additional liability.

   END OF TERMS AND CONDITIONS

   APPENDIX: How to apply the Apache License to your work.

      To apply the Apache License to your work, attach the following
      boilerplate notice, with the fields enclosed by brackets "[]"
      replaced with your own identifying information. (Don't include
      the brackets!)  The text should be enclosed in the appropriate
      comment syntax for the file format. We also recommend that a
      file or class name and description of purpose be included on the
      same "printed page" as the copyright notice for easier
      identification within third-party archives.

   Copyright [yyyy] [name of copyright owner]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0

   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
```

### MIT

下列各项版权声明分别适用于其对应组件；共同的许可正文完整保留如下：

```text
MIT License

以下版权声明分别适用于各自上游组件；其共同的 MIT 许可正文见下方。

ConvNeXt
Copyright (c) Meta Platforms, Inc. and affiliates.

Vocos
Copyright (c) 2023 Charactr Inc.

Latent Diffusion（残差模块候选来源）
Copyright (c) 2022 Machine Vision and Learning Group, LMU Munich

下列许可正文分别适用于上述组件，不改变各自的版权归属：

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
