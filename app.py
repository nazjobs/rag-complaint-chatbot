import gradio as gr
from src.rag_pipeline import RAGPipeline

# Initialize once
print("🚀 Booting up System...")
rag = RAGPipeline()


def chatbot_response(message, history):
    # 1. Check for empty input
    if not message:
        return "", history

    # Initialize history if None
    if history is None:
        history = []

    # 2. Run RAG Pipeline
    try:
        response = rag.query(message)
        answer = response["answer"]
        docs = response["source_documents"]

        # 3. Format Evidence (HTML for nice dropdowns)
        evidence_text = (
            "\n\n<details><summary><b>📚 View Verified Sources</b></summary>\n"
        )
        for i, doc in enumerate(docs):
            meta = doc.metadata
            evidence_text += f"<p><b>Source {i + 1}: {meta.get('product', 'Product')}</b> (ID: {meta.get('complaint_id')})<br>"
            evidence_text += f'<i>"{doc.page_content[:200]}..."</i></p>\n'
        evidence_text += "</details>"

        full_response = answer + evidence_text

        # 4. Append to History (DICTIONARY FORMAT)
        # This satisfies the "Data incompatible" error
        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": full_response})

        return "", history

    except Exception as e:
        error_msg = f"⚠️ System Error: {str(e)}"
        history.append({"role": "assistant", "content": error_msg})
        return "", history


# Build UI
custom_css = """
#chatbot {height: 600px; overflow-y: auto;}
"""

with gr.Blocks(title="CreditTrust AI Analyst", css=custom_css) as demo:
    gr.Markdown("# 🏦 CreditTrust Intelligent Complaint Analysis")
    gr.Markdown(
        "Ask questions about customer complaints. The AI uses RAG to retrieve real evidence."
    )

    # Components
    # We DO NOT pass 'type="messages"' here to avoid TypeError
    # But we DO pass dictionaries in the function above
    chat_interface = gr.Chatbot(
        elem_id="chatbot", label="Discussion", avatar_images=(None, "🤖")
    )
    msg_box = gr.Textbox(
        placeholder="E.g., What are the issues with Money Transfers?",
        label="Your Question",
    )

    with gr.Row():
        submit_btn = gr.Button("Analyze", variant="primary")
        clear_btn = gr.ClearButton([msg_box, chat_interface])

    # Event Listeners
    msg_box.submit(
        chatbot_response, [msg_box, chat_interface], [msg_box, chat_interface]
    )
    submit_btn.click(
        chatbot_response, [msg_box, chat_interface], [msg_box, chat_interface]
    )

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
    )
