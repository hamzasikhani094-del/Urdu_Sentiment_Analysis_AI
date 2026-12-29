import gradio as gr
from model import predict_sentiment


def analyze_urdu_text(text):
    sentiment, scores = predict_sentiment(text)
    return sentiment, scores


with gr.Blocks(title="UrduSense AI - Intelligent Urdu Sentiment Analysis System") as demo:
    gr.Markdown(
        """
        # UrduSense AI
        ### Intelligent Urdu Sentiment Analysis System
        **Student Name:** Muhammad Hamza Shahid  
        **Registration No:** 2024-UAM-4637  
        **University:** MNS University of Agriculture, Multan
        ---
        """
    )

    with gr.Row():
        with gr.Column():
            text_input = gr.Textbox(
                label="Urdu Text Input (اردو جملہ لکھیں)",
                placeholder="مثال: یہ پروڈکٹ بہت شاندار اور معیاری ہے۔",
                lines=4
            )
            submit_btn = gr.Button("Analyze Sentiment", variant="primary")

        with gr.Column():
            sentiment_output = gr.Textbox(label="Predicted Sentiment (نتیجہ)")
            confidence_output = gr.Label(num_top_classes=3, label="Confidence Scores")

    gr.Examples(
        examples=[
            ["یہ پروڈکٹ بہت شاندار اور معیاری ہے۔"],
            ["انٹرنیٹ کی سپیڈ آج بہت سست ہے، کام نہیں ہو رہا۔"],
            ["آج پیر کا دن ہے اور تاریخ 29 دسمبر ہے۔"],
        ],
        inputs=text_input
    )

    submit_btn.click(
        fn=analyze_urdu_text,
        inputs=text_input,
        outputs=[sentiment_output, confidence_output]
    )

if __name__ == "__main__":
    demo.launch()