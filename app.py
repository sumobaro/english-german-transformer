
import os
import torch
import streamlit as st
import sentencepiece as spm
import model_architectures as arch

# ==========================================
# WEBSITE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="English-German Transformer",
    page_icon="🌍",
    layout="wide"
)

APP_DIR = os.path.dirname(os.path.abspath(__file__))

DEVICE = torch.device("cpu")

PAD_IDX = 0
BOS_IDX = 2
EOS_IDX = 3
MAX_LENGTH = 64

# ==========================================
# MODEL CONFIGURATION
# ==========================================

MODEL_BUILDERS = {
    "Baseline": lambda: arch.Transformer(
        8000, 256, 8, 512, 3, 0.1
    ),

    "Linformer": lambda: arch.LinformerTransformer(
        8000, 256, 8, 512, 3, 64, 32, 0.1
    ),

    "Gated FFN": lambda: arch.GatedTransformer(
        8000, 256, 8, 512, 3, 0.1
    ),

    "Pre-LN": lambda: arch.PreLNTransformer(
        8000, 256, 8, 512, 3, 0.1
    ),

    "Combined Improved": lambda: arch.ImprovedTransformer(
        8000, 8000, 256, 8, 512, 3, 0.1, 64, 32
    )
}

CHECKPOINT_FILES = {
    "Baseline": "baseline_best.pt",
    "Linformer": "linformer_best.pt",
    "Gated FFN": "gated_ffn_best.pt",
    "Pre-LN": "preln_best.pt",
    "Combined Improved": "combined_improved_best.pt"
}

# ==========================================
# LOAD TOKENIZER
# ==========================================

@st.cache_resource
def load_tokenizer():
    tokenizer = spm.SentencePieceProcessor()

    tokenizer_path = os.path.join(
        APP_DIR, "english_german.model"
    )

    tokenizer.load(tokenizer_path)

    return tokenizer

# ==========================================
# LOAD SELECTED MODEL
# ==========================================

@st.cache_resource
def load_model(model_name):

    model = MODEL_BUILDERS[model_name]().to(DEVICE)

    checkpoint_path = os.path.join(
        APP_DIR,
        CHECKPOINT_FILES[model_name]
    )

    checkpoint = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=True
    )

    model.eval()

    return model

# ==========================================
# GREEDY DECODING
# ==========================================

def translate_text(model, tokenizer, english_text, model_name):

    tokens = tokenizer.encode(
        english_text,
        out_type=int
    )

    tokens = tokens[:MAX_LENGTH - 2]

    src_ids = [BOS_IDX] + tokens + [EOS_IDX]

    src_ids += [PAD_IDX] * (
        MAX_LENGTH - len(src_ids)
    )

    src = torch.tensor(
        [src_ids],
        dtype=torch.long,
        device=DEVICE
    )

    generated = torch.tensor(
        [[BOS_IDX]],
        dtype=torch.long,
        device=DEVICE
    )

    with torch.no_grad():

        for _ in range(MAX_LENGTH - 1):

            if model_name == "Combined Improved":

                src_mask = arch.create_padding_mask(src)

                tgt_mask = arch.create_decoder_mask(generated)

                predictions = model(
                    src,
                    generated,
                    src_mask=src_mask,
                    tgt_mask=tgt_mask
                )

            else:

                predictions = model(
                    src,
                    generated
                )

            next_token = predictions[:, -1, :].argmax(dim=-1)

            generated = torch.cat(
                [generated, next_token.unsqueeze(1)],
                dim=1
            )

            if next_token.item() == EOS_IDX:
                break

    output_ids = generated.squeeze(0).tolist()

    output_ids = [
        token for token in output_ids
        if token not in [BOS_IDX, EOS_IDX, PAD_IDX]
    ]

    return tokenizer.decode(output_ids)

# ==========================================
# SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🌍 EN-DE Translator")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Translate",
        "Performance",
        "About"
    ]
)

st.sidebar.markdown("---")

st.sidebar.caption(
    "English-German Neural Machine Translation"
)

# ==========================================
# HOME PAGE
# ==========================================

if page == "Home":

    st.title("English-German Neural Machine Translation")

    st.subheader(
        "An Improved Transformer Encoder-Decoder Architecture"
    )

    st.markdown("""
    Welcome to the demonstration of an improved
    Transformer-based neural machine translation system.

    This project investigates how efficient attention,
    gated feed-forward networks and Pre-Layer Normalization
    can be incorporated into Transformer architectures
    for English-to-German translation.
    """)

    st.markdown("---")

    col1, col2, col3 = st.columns(3)

    col1.metric("Models Developed", "5")
    col2.metric("Training Epochs", "10")
    col3.metric("Best BLEU Score", "24.45")

    st.markdown("### Explore the application")

    st.write("""
    - **Translate:** Translate English sentences into German.
    - **Performance:** Explore the experimental results.
    - **About:** Learn about the research and model architectures.
    """)

    st.info(
        "The Combined Improved Transformer is selected "
        "as the default translation model."
    )

# ==========================================
# TRANSLATION PAGE
# ==========================================

elif page == "Translate":

    st.title("English to German Translation")

    st.write(
        "Enter an English sentence and select a trained "
        "Transformer model."
    )

    model_name = st.selectbox(
        "Select Transformer Architecture",
        list(MODEL_BUILDERS.keys()),
        index=4
    )

    english_text = st.text_area(
        "Enter English Text",
        placeholder="Example: A man is riding a bicycle on the street.",
        height=150
    )

    if st.button("Translate", type="primary"):

        if not english_text.strip():

            st.warning("Please enter an English sentence.")

        else:

            try:

                with st.spinner(
                    f"Loading {model_name} and translating..."
                ):

                    tokenizer = load_tokenizer()
                    model = load_model(model_name)

                    german_text = translate_text(
                        model,
                        tokenizer,
                        english_text.strip(),
                        model_name
                    )

                st.success("Translation completed!")

                st.markdown("### German Translation")

                st.text_area(
                    "Output",
                    value=german_text,
                    height=120
                )

                st.caption(
                    f"Model used: {model_name}"
                )

            except Exception as error:

                st.error(
                    f"Translation error: {str(error)}"
                )

# ==========================================
# PERFORMANCE PAGE
# ==========================================

elif page == "Performance":

    st.title("Model Performance Dashboard")

    st.write(
        "Experimental comparison of the five trained architectures."
    )

    performance_data = {
        "Model": [
            "Baseline",
            "Linformer",
            "Gated FFN",
            "Pre-LN",
            "Combined Improved"
        ],

        "BLEU Score": [
            20.1032,
            22.9860,
            19.9234,
            18.4441,
            24.4545
        ],

        "Validation Loss": [
            2.7597,
            2.5918,
            2.7389,
            2.8211,
            2.5987
        ]
    }

    st.table(performance_data)

    st.markdown("### BLEU Score Comparison")

    st.image(
        os.path.join(APP_DIR, "bleu_comparison.png"),
        use_container_width=True
    )

    st.markdown("### Training and Validation Loss")

    st.image(
        os.path.join(APP_DIR, "loss_curves.png"),
        use_container_width=True
    )

    st.markdown("### Validation Loss Comparison")

    st.image(
        os.path.join(APP_DIR, "validation_loss_comparison.png"),
        use_container_width=True
    )

    st.success(
        "The Combined Improved Transformer achieved "
        "the highest test BLEU score of 24.4545."
    )

# ==========================================
# ABOUT PAGE
# ==========================================

elif page == "About":

    st.title("About This Research Project")

    st.markdown("""
    ### Research Objective

    The project investigates an improved Transformer
    encoder-decoder architecture for English-to-German
    neural machine translation.

    ### Architectures Evaluated

    **1. Baseline Transformer**

    The standard encoder-decoder Transformer architecture.

    **2. Linformer Transformer**

    Incorporates efficient attention through sequence
    projection.

    **3. Gated FFN Transformer**

    Uses a gated feed-forward network to control
    information flow.

    **4. Pre-LN Transformer**

    Applies layer normalization before the main
    sublayers.

    **5. Combined Improved Transformer**

    Combines efficient attention, gated feed-forward
    networks and Pre-Layer Normalization.

    ### Experimental Configuration

    - Dataset: Multi30k
    - Language direction: English to German
    - Vocabulary size: 8,000
    - Embedding dimension: 256
    - Attention heads: 8
    - Feed-forward dimension: 512
    - Encoder layers: 3
    - Decoder layers: 3
    - Training epochs: 10
    - Batch size: 64

    ### Best Experimental Result

    The Combined Improved Transformer achieved a
    BLEU score of 24.4545 on the test dataset.

    """)

    st.markdown("---")

    st.caption(
        "English-German Neural Machine Translation Research Demonstration"
    )
