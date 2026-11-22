"""
Built-in sample documents for the chat index.
Six bilingual (Persian/English) demo documents used to seed the vector
store so the Chat flow works out of the box.
"""

SAMPLE_DOCS = [
    {
        "id": "doc_1",
        "text": "هوش مصنوعی (AI) شاخه‌ای از علوم رایانه است که به ساخت ماشین‌های هوشمند می‌پردازد. یادگیری ماشین و یادگیری عمیق زیرمجموعه‌های آن هستند.",
        "metadata": {"source": "persian_ai", "category": "technology"}
    },
    {
        "id": "doc_2",
        "text": "مدل nvidia/nemotron-3.5-embed-8b یک مدل چندزبانه برای تولید بردارهای متنی است که عملکرد بسیار خوبی در زبان فارسی و جستجوی معنایی دارد.",
        "metadata": {"source": "persian_embedding", "category": "nlp"}
    },
    {
        "id": "doc_3",
        "text": "Large Language Models (LLMs) like GPT-4 and Claude are trained on massive text datasets to generate human-like text and perform complex reasoning tasks.",
        "metadata": {"source": "english_llm", "category": "ai"}
    },
    {
        "id": "doc_4",
        "text": "Chromadb is an open-source vector database designed for storing and querying embeddings. It is lightweight and perfect for local development.",
        "metadata": {"source": "english_db", "category": "database"}
    },
    {
        "id": "doc_5",
        "text": "در سیستم RAG (تولید افزوده شده با بازیابی)، ابتدا اسناد مرتبط از دیتابیس برداری پیدا می‌شوند، سپس به مدل زبان بزرگ داده می‌شوند تا پاسخ دقیق‌تری تولید کنند.",
        "metadata": {"source": "persian_rag", "category": "system"}
    },
    {
        "id": "doc_6",
        "text": "روش ارزیابی Precision@k یعنی چه نسبتی از k سند بازیابی‌شده، واقعاً مرتبط هستند. این متریک در ارزیابی سیستم‌های جستجو بسیار مهم است.",
        "metadata": {"source": "persian_eval", "category": "evaluation"}
    }
]
