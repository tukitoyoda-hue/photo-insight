import streamlit as st
import torch
import torch.nn as nn
from torchvision import models

st.title("📸 Photo Insight")

# モデルを読み込む関数
@st.cache_resource
def load_model():

    model = models.resnet18(weights=None)

    # 4クラス分類用に変更
    model.fc = nn.Linear(
        model.fc.in_features,
        4
    )

    # 学習済みの重みを読み込む
    model.load_state_dict(
        torch.load(
            "photo_classifier.pth",
            map_location="cpu",
            weights_only=True
        )
    )

    model.eval()

    return model

# モデルを読み込む
model = load_model()

st.success("ResNet18モデルの読み込みに成功しました！")
from PIL import Image
from torchvision import transforms

# 分類カテゴリ
classes = ["animal", "food", "other", "place"]

# 画像の前処理
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# 写真アップロード
uploaded_files = st.file_uploader(
    "写真をアップロードしてください",
    type=["jpg", "jpeg", "png"],
    accept_multiple_files=True
)

# カテゴリごとの枚数を記録
counts = {
    "animal": 0,
    "food": 0,
    "other": 0,
    "place": 0
}

# 複数写真の分類
if uploaded_files:

    st.subheader("AIによる分類結果")

    for uploaded_file in uploaded_files:

        # 画像を読み込む
        image = Image.open(uploaded_file).convert("RGB")

        # 前処理
        input_tensor = transform(image).unsqueeze(0)

        # 推論
        model.eval()

        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)

            confidence, predicted = torch.max(
                probabilities, 1
            )

        # 予測カテゴリ
        predicted_class = classes[predicted.item()]

        # カテゴリの枚数を加算
        counts[predicted_class] += 1

        # 結果表示
        st.image(image, width=250)

        st.write(f"ファイル名：{uploaded_file.name}")
        st.write(f"予測カテゴリ：{predicted_class}")
        st.write(f"予測スコア：{confidence.item() * 100:.2f}%")

        st.divider()

    # 集計結果
    st.subheader("📊 写真の分類集計")

    for category, count in counts.items():
        st.write(f"{category}：{count}枚")
    # 棒グラフを表示
    st.subheader("📈 カテゴリ別の割合")

    st.bar_chart(counts)

    # 最も多いカテゴリを取得
    top_category = max(counts, key=counts.get)

    # 全体の写真枚数
    total_images = sum(counts.values())

    # 割合を計算
    percentage = counts[top_category] / total_images * 100

    # 分析コメント
    st.subheader("🔍 あなたの写真の傾向")

    st.write(
        f"今回アップロードした写真では、"
        f"「{top_category}」が最も多く、"
        f"全体の{percentage:.1f}%を占めています。"
    )
    