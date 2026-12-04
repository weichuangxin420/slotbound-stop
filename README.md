# Slotbound 停转助手

在 Windows 上读取 Slotbound 的转轴画面。当一列的三个格子符合目标图标时，点击该列的 STOP，等停稳后复核结果。三列使用同一个目标。

## 主要能力

- 本机控制页支持指定图标或自动选择目标，也能开始监听、停止监听和查看三列的确认结果。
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

双击 `open_slotbound_page.cmd` 打开本机控制页。选好目标，点击「开始监听」，再切回游戏窗口。出现红色 STOP 后，助手会识别转轴。可以点页面上的「停止监听」，也可以在游戏里按 `Esc` 结束监听。

也可以用命令行运行，或检查一张自己保存的窗口截图。

```powershell
uv run --script slotbound_stop.py --target 长枪
uv run --script slotbound_stop.py --target 任意 --timeout 180
uv run --script slotbound_stop.py --inspect .\slotbound.png
```

## 停转时机

助手根据转轴画面判断图标，在即将对齐时点 STOP。停稳后会复核这一列，如果无法确认结果便结束监听。帧率、窗口布局和游戏更新都可能影响识别和落点。图标外观变化后可以重新采样。

## 许可证

源码使用 [MIT 许可证](LICENSE)。识别样本和校准文件由玩家从自己的游戏画面生成，保存在本机。
