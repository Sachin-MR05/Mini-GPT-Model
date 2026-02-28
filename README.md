Tokenization in NLP
    Tokenization is the process of converting raw text into a format that can be understood and processed by machine learning models. It involves breaking down text into smaller units called tokens, which can be words, subwords, or characters. Tokenization is a crucial step in natural language processing (NLP) tasks, as it allows models to understand and analyze text data effectively.
# Steps involved in tokenization:
1. Text Preprocessing: This step involves cleaning the text data by removing punctuation, converting to lowercase, and handling special characters. This helps in standardizing the text and reducing noise.
2. Tokenization: The cleaned text is then split into tokens. Depending on the tokenizer used, this can be done at the word level, subword level, or character level. For example, a word-level tokenizer would split the sentence "I love NLP" into ["I", "love", "NLP"], while a subword tokenizer might split it into ["I", "lo", "ve", "NLP"].
3. Vocabulary Creation: After tokenization, a vocabulary is created that maps each unique token to a unique integer ID. This allows the model to work with numerical data instead of raw text.
4. Encoding: Once the tokens are mapped to their corresponding IDs, they can be further processed into embeddings, which are dense vector representations of the tokens. These embeddings capture semantic information about the tokens and are used as input to machine learning models.

# There are different Tokenizers avaivable :
1. SentencePiece tokenizer
2. Byte Pair Encoding (BPE) tokenizer
3. WordPiece tokenizer
4. pre-trained word-embeddings like (word2vec, GloVe, FastText) can also be used as tokenizers.
5. Hugging face embeddin model

# Tere are mainly tow options while choosing the tokenizer:
1. Training a oru own tokenizer wiht out our own dataset
2. Using a pre-trained tokenizer from Hugging Face library, which is trained on a large corpus of text data and can be used for various NLP tasks without the need for additional training.
    Not all the pretrained transformers give the same way of spliting the text into tokens. 
    *For example* 
     BERT uses WordPiece tokenization, while GPT-2 uses Byte Pair Encoding (BPE) tokenization. The choice of tokenizer can affect the performance of the model, as different tokenization methods may capture different aspects of the text data. It is important to choose a tokenizer that is compatible with the specific transformer model being used and the task at hand.

#Why we need our own tokenizer?
    While pre-trained tokenizers can be convenient and effective for many NLP tasks, there are certain scenarios where training your own tokenizer may be beneficial.
     For example,
        if you have a specialized domain or language that is not well-represented in existing pre-trained tokenizers, training your own tokenizer can help capture the unique characteristics of your data. 

        Medical or legal text, for instance, may contain specific terminology that is not adequately captured by general-purpose tokenizers.

        Making a custom multi language mixed tokenizer can be useful when working with multilingual datasets, as it can help capture the nuances of different languages and improve the performance of the model on multilingual tasks.
