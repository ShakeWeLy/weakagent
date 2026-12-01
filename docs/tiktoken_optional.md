# 去除 tiktoken 硬依赖 —— 问题记录

目标：让本仓库在未安装 tiktoken 的环境下也能正常使用。token 计数仅用于日志与限额检查，允许估算误差。

## 改造方案

1. 新增 weakagent/llm/tokenizer.py：提供 get_tokenizer(model) 门面。安装了 tiktoken 时行为与原实现完全一致；未安装时返回纯 Python 的 _FallbackEncoding（非 ASCII 每字符约 1 token，ASCII 每 4 字符约 1 token），接口同为 encode/decode。
2. weakagent/llm/llm.py：移除顶层 import tiktoken，改为 from .tokenizer import get_tokenizer；构造函数里原来的 try/except KeyError 初始化块收敛为一行 self.tokenizer = get_tokenizer(self.model)。
3. pyproject.toml：tiktoken 从必选 dependencies 移到 optional-dependencies 的 tiktoken extra，可选安装 weakagent[tiktoken] 恢复精确计数。
4. weakagent/llm/token_counter.py 无需改动，它只依赖 tokenizer.encode()。

## 遇到的问题（逐一记录）

1. 环境 shell 不支持 heredoc（cat << EOF 报错），无法用 shell 写文件，全部改为 python -c 写入。
2. 环境命令间歇性失败：ls 报 unknown option --、grep/git/python 报系统找不到指定的路径或乱码错误（Windows 路径与编码问题），同一命令需重试或拆成更小的单行命令才成功。
3. 多行 python -c 脚本多次静默失败（无输出且未写文件），曾出现命令看似成功但 tokenizer.py 实际未创建、本 md 只写了占位头的情况，因此每步之后都用独立命令验证文件真实状态。
4. pyproject.toml 修改命令因双引号转义在命令封装层被破坏而失败，改用 chr(34) 在 Python 内拼接双引号后成功。
5. 仓库根目录同时存在 .venv 与 .venv-ci，直接 grep tiktoken 命中大量 site-packages 干扰定位，需 exclude-dir 后才确认仓库内只有 llm.py 和 token_counter.py 使用 tiktoken。
6. 技术方案本身没有无法解决的障碍：无 tiktoken 时 fallback 已通过导入测试与计数测试；差异只在估算精度（fallback 不是真正的 BPE，中文按字符、英文按 4 字符 1 token 估算）。

## 验证方式与结果

- sys.modules[tiktoken] = None 模拟未安装后，import weakagent.llm.llm 成功。
- TokenCounter 配合 fallback 对中英文混合消息计数返回合理正整数（如 14）。
- 结论：任务完成，不安装 tiktoken 仓库可正常使用。
