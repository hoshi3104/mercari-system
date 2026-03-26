# mercari-system

メルカリ向けの商品画像を解析し、改善ポイントの提示と改善画像例の生成を行う Streamlit アプリです。

## 画面の種類

このリポジトリには、用途の異なる 3 つの画面があります。

- 通常版: `src/mercari-system.py`
- 簡易画面版: `src/mercari-system-simple.py`
- 英語版: `src/mercari-system-english.py`


## できること

- 商品画像をアップロードして解析する
- 売れにくい要素を表示する
- 改善の方向性をテキストで提示する
- OpenAI 画像生成 API を使って改善画像例を生成する
- ブランド情報に応じた背景色の提案を行う

## 必要なもの

- Python 3.10 以上
- OpenAI API キー
- OpenAI アカウント側の利用可能クレジット
- 学習済みモデルファイル

注意:

- このシステムは画像生成に `gpt-image-1.5` を利用します。
- そのため `OPENAI_API_KEY` の設定に加えて、OpenAI 側で利用可能なクレジットが必要です。

## セットアップ

1. リポジトリを clone します。

```bash
git clone <your-repo-url>
cd mercari-system
```

2. 仮想環境を作成して有効化します。

Windows PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

3. 依存ライブラリをインストールします。

```bash
pip install -r requirements.txt
```

補足:

- `torch` は環境によって追加設定が必要な場合があります。
- GPU 環境では、PyTorch 公式サイトの案内に従ってインストールする方が安全です。

4. `.env` を作成します。

Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

macOS / Linux:

```bash
cp .env.example .env
```

最低限必要な設定:

```env
OPENAI_API_KEY=your_api_key_here
```

必要に応じて使える設定:

- `MERCARI_SAVE_DIR`
- `YOLO_WEIGHTS_PATH`
- `SAM_CHECKPOINT_PATH`
- `MERCARI_BG_CSV_PATH`
- `ANGLE_MODEL_PATH`
- `ANGLE_CLASSES_PATH`
- `BOX_MODEL_PATH`
- `BOX_CLASSES_PATH`
- `OPENAI_IMAGE_MODEL`

5. モデルファイルを準備します。

- GitHub に含まれている軽量ファイルはそのまま使えます。
- `cnn_final.keras` は Hugging Face Hub から取得して `data/models/` に配置してください。
- YOLO weights は GitHub に含まれています。

## 起動方法

通常版:

```bash
streamlit run src/mercari-system.py
```

簡易画面版:

```bash
streamlit run src/mercari-system-simple.py
```

英語版:

```bash
streamlit run src/mercari-system-english.py
```

## モデルファイル

### GitHub に含まれるファイル

- `data/models/classes.pkl`
- `data/models/xgb_2050_model.json`
- `data/models/xgb_2050_model.pkl`
- `detect/Yolo11n-shoesdetection-20250708-135858/weights/best.pt`
- `detect/Yolo11n-shoesdetection-20250708-135858/weights/last.pt`

### Hugging Face Hub から取得するファイル

- `cnn_final.keras`

Hugging Face Hub 配布先:

- https://huggingface.co/hoshi-3104/cnn_final.keras/tree/main

### 別途取得が必要なファイル

- `sam_vit_l_0b3195.pth`

`sam_vit_l_0b3195.pth` について:

- Segment Anything のモデルファイルです。
- このリポジトリでは `sam_vit_l_0b3195.pth` を前提にしています。
- 自分の Hugging Face Hub に置いた同名ファイルをそのままダウンロードして使うこともできます。
- あるいは Segment Anything 公式の案内に従って、自分で任意の SAM モデルを取得することもできます。
- SAM には `vit_l` や `vit_h` など複数バージョンがあります。
- 別バージョンを使う場合は、モデルファイルの配置や設定値を自分の環境に合わせて調整してください。
- 公式リポジトリ: https://github.com/facebookresearch/segment-anything
- 取得後は `data/models/` に配置してください。

補足:

- 箱判定モデルが別ファイルの場合は、`.env` で `BOX_MODEL_PATH` と `BOX_CLASSES_PATH` を指定してください。
- YOLO weights を別の場所に置く場合は、`.env` で `YOLO_WEIGHTS_PATH` を指定してください。

## 公開リポジトリに含めていないもの

- `.env`
- `sam_vit_l_0b3195.pth`
- Hugging Face Hub で配布する重いモデル
- `outputs/` の生成物
- `system-images/` の生成物

## よくある確認ポイント

- `OPENAI_API_KEY` が `.env` に設定されているか
- OpenAI アカウントに利用可能クレジットがあるか
- `data/models/` に必要ファイルが揃っているか
- Hugging Face Hub から取得したファイルを正しい場所に置いたか
- YOLO weights の場所が正しいか
- 起動コマンドが使いたい画面に合っているか
