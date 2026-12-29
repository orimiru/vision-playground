# Orimiru — Vision Playground

**Weaving perspectives into clarity.** ／ 視点を織り重ね、世界を鮮明に。

画像や映像から「数える・測る・比べる・読み取る」。Computer Vision でできることを、
ブラウザ上で実際に触って確かめられる体験型のデモ集です。重いAIモデルは手元のGPU 1枚で
事前に実行し、サイト自体は静的ファイルだけで構成しているため、サーバーも維持費も不要です。

[English README](README.md)

## 試してみる

**<https://orimiru.github.io/vision-playground/>** — インストール不要で、スマートフォンでもそのまま開けます。

<a href="https://orimiru.github.io/vision-playground/"><img src="docs/assets/qr-site.png" width="160" alt="https://orimiru.github.io/vision-playground/ のQRコード"></a>

スマートフォンのカメラで読み取るとサイトが開きます。

> 現在の状態: 公開済みで、開発は継続中です。いま実際に動くものは [docs/STATUS.md](docs/STATUS.md) に
> 記載しています。サイト上で「ベータ」と表示しているデモは未完成で、実機の iPhone での確認はまだ行っていません。

## デモ一覧

| # | デモ | できること |
|---|---|---|
| 01 | Count Anything | 1つタップすると、似たものをすべて数える |
| 02 | Spot the Difference | 2枚の写真から変化した箇所を見つける |
| 03 | Empty Room AI | 室内写真から家具を取り除く |
| 04 | Video to Manual | 作業動画から写真付きの手順書を作る |
| 05 | Measure Anything | 2点をタップして実際の距離を測る |
| 06 | Paper to Excel | 紙の帳票を編集できる表に変換する |
| 07 | Find Anything | 言葉で画像の中の物体を探す |
| 08 | Product Studio | 商品写真をEC向けの画像に仕上げる |
| 09 | Motion Coach | 端末上でリアルタイムに姿勢を推定する |
| 10 | Image to 3D | 1枚の画像から3Dオブジェクトを作る |

各デモには、結果がどのように作られているかを必ず表示します。**事前計算したAI結果**、
**ブラウザ内で対話的に解析**（保存済みの結果から端末内でその場で計算）、
**端末上でAIを実行** の3種類です。データがサーバーに送られることはありません。

## 仕組み

```
ローカルの RTX 5080 ──► pipelines/<demo> ──► frontend/public/demos/<demo>/<sample>/
 （オフライン）           SAM, DINOv2, OCR…     manifest.json と軽量なアセット
                                                      │
                                    静的サイト（GitHub Pages）──► ブラウザ
```

詳しくは [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) を参照してください。

## はじめかた

必要なもの：Linux、`make`、`curl`、[uv](https://docs.astral.sh/uv/)。推論を実行する場合は
NVIDIA GPU（本プロジェクトは RTX 5080 16GB 1枚を前提にしています）。Node.js はセットアップ
スクリプトがプロジェクトフォルダ内に導入するため、グローバル環境は変更しません。

```bash
make setup     # Node を .tools/ に導入、npm ci、Python 環境 (uv)、Playwright ブラウザ
make doctor    # 環境の確認
make dev       # http://127.0.0.1:5173
```

生成済みのデモ用アセットはリポジトリに含まれているので、GPU がなくてもサイトは動きます。

## コマンド

| コマンド | 内容 |
|---|---|
| `make dev` / `make build` / `make preview` | 開発サーバー／本番ビルド／ビルド結果の確認 |
| `make test` | 単体テスト（pytest + Vitest） |
| `make e2e` | Playwright による E2E テスト（Chromium・WebKit、PC・モバイル。`ARGS="…"` で絞り込み） |
| `make lint` / `make typecheck` / `make check` | ruff + oxlint／tsc strict／CI と同じ一式 |
| `make infer DEMO=<id>` | デモの推論パイプラインを実行。`SAMPLE=<id>` で1件だけ、`FORCE=1` でキャッシュを無視 |
| `make infer-all` | 全パイプラインを実行（生成済みのサンプルはスキップ） |
| `make export DEMO=<id>` | `infer` の別名（書き出しは推論の最終段。キャッシュ済みの推論は再利用） |
| `make test-demo DEMO=<id>` | デモ単位のテスト |
| `make new-demo NAME=<id>` | 新しいデモの雛形を作成 |
| `make status` | デモごとの生成物の有無 |
| `make gpu-status` | GPU ロックの保持者と VRAM |
| `make assets-check` | マニフェスト・ファイル・容量の検証 |
| `make report` | サンプルごとの推論時間と最大 VRAM |
| `make build-pages` | GitHub Pages のサブパス向けビルド |

## ディレクトリ構成

```
frontend/     React + TypeScript + Vite + Tailwind の静的サイト
pipelines/    オフライン推論パイプライン（GPU ロック・キャッシュ・書き出しの共通基盤を含む）
schemas/      Python と TypeScript で共有するアセットマニフェストのスキーマ
tests/        pytest          scripts/   セットアップと補助スクリプト
docs/         ドキュメント
```

## ドキュメント

まず [AGENTS.md](AGENTS.md)（プロジェクトのルール）と [docs/STATUS.md](docs/STATUS.md)
（現在の作業状況）を読んでください。続いて
[ARCHITECTURE](docs/ARCHITECTURE.md)・[ADDING_A_DEMO](docs/ADDING_A_DEMO.md)・
[DEVELOPMENT](docs/DEVELOPMENT.md)・[GPU_GUIDE](docs/GPU_GUIDE.md)・
[MODEL_REGISTRY](docs/MODEL_REGISTRY.md)・[DATA_REGISTRY](docs/DATA_REGISTRY.md)・
[LICENSE_AUDIT](docs/LICENSE_AUDIT.md)・[DEPLOYMENT](docs/DEPLOYMENT.md)・
[TROUBLESHOOTING](docs/TROUBLESHOOTING.md) があります。

## ライセンス

モデル・データセット・サンプル画像は、それぞれのライセンスに従います。使用しているものは
すべて [docs/LICENSE_AUDIT.md](docs/LICENSE_AUDIT.md) に記載しています。本リポジトリ自体の
コードのライセンスは未決定です。
