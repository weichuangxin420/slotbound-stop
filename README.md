# Slotbound 停转助手

在 Windows 上读取 Slotbound 的转轴画面。当一列的三个格子符合目标图标时，点击该列的 STOP，等停稳后复核结果。三列使用同一个目标。

## 主要能力

- 本机控制页支持指定图标或自动选择目标，也能开始监听、停止监听和查看三列的确认结果。
- 长期运行模式可以连续处理多轮手动停转。
- 刷天赋模式默认寻找「血浴」或「多才多艺」，任意一个命中即停在职业转职界面。
- 控制页可查看累计遇到的天赋，也可以使用仅收集模式持续积累记录。
- 小丑帽可代替任意普通图标。以长枪为目标时，两个长枪加一个小丑帽就能触发停转。控制页显示每格实际停下的图标。
- 自动模式可以先确认全是小丑帽的一列，随后由首组匹配的普通图标确定整盘目标。指定小丑帽为目标时，每格都需要是小丑帽。

## 安装与运行

### 环境要求

需要 Windows、窗口模式下的 Slotbound，以及 `uv`。转轴定位以 1280×720 的游戏客户区为参考。[uv 安装文档](https://docs.astral.sh/uv/getting-started/installation/)

```powershell
git clone https://github.com/weichuangxin420/slotbound-stop.git
cd slotbound-stop
```

### 首次校准

1. 运行采样命令，切回 Slotbound，让三列在红色 STOP 按钮出现后继续转动，直到采样结束。

   ```powershell
   uv run --script calibrate_slotbound.py capture
   ```

2. 打开 `.slotbound-calibration/gallery.png`，从中选出王冠、盾牌、弓箭、法师帽、长枪、马、小丑帽各一个完整图标，记下编号。如果缺少图标，可以再采一批。
3. 运行下方命令，按提示输入七个编号。校准工具会在项目目录生成 `slotbound_symbols.npz`。

   ```powershell
   uv run --script calibrate_slotbound.py build
   ```

### 启动助手

双击 `open_slotbound_page.cmd` 打开本机控制页。选好目标和监听模式，点击「开始监听」，再切回游戏窗口。可以点页面上的「停止监听」，也可以在游戏里按 `Esc` 结束监听。

选「长期运行」时，助手会等到至少一列确实在滚动且该列的红色 STOP 可用，再读取当前选项并开始本轮匹配。在匹配期间改选图标，会在下一轮开始时生效。选「自动」时，每轮重新确定目标。每轮成功、失败或超时后，等本轮的 STOP 均不可用，再监听下一轮。切出游戏时等待，游戏窗口回到前台后继续检测。

选「刷天赋」时，目标框可用顿号或逗号分隔多个名称。切回 Slotbound 后，助手检测到「职业转职」才会悬浮读取天赋，每轮每张卡最多悬浮一次。确认任意一张命中目标就停在当前画面，职业由你选择。

两张卡都明确不匹配时，助手发送 Esc，再逐步识别并选择 X、是、Play、Endless、深邃洞窟、Save Data。这轮没有命中且至少一张卡读不清时，助手结束本次监听并留在当前画面。菜单无法确认时助手暂停重开并报告当前步骤。

勾选「仅收集天赋，持续重开」可忽略目标继续记录，直到主动停止或菜单无法确认。记录按名称去重，存在本机的 `talent_collection.json`。控制页显示已遇到的名称。

刷天赋使用中文 OCR，首次启动会由 `uv` 安装 `rapidocr-onnxruntime`。悬浮点以 1280×720 游戏客户区为参考，菜单需要与预设名称匹配。

也可以用命令行运行，或检查一张自己保存的窗口截图。

```powershell
uv run --script slotbound_stop.py --target 长枪
uv run --script slotbound_stop.py --target 任意 --timeout 180
uv run --script slotbound_stop.py --inspect .\slotbound.png
```

## 停转时机

助手根据转轴画面判断图标，在即将对齐时点 STOP。停稳后会复核这一列，如果无法确认结果便结束本轮匹配。帧率、窗口布局和游戏更新都可能影响识别和落点。图标外观变化后可以重新采样。

## 许可证

源码使用 [MIT 许可证](LICENSE)。识别样本和校准文件由玩家从自己的游戏画面生成，保存在本机。
