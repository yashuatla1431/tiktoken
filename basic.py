import regex as re


class BasicTokenizer():
    def __init__(self, num_merges, verbose=True):
        self.no_of_merges = num_merges
        self.vocab = {}
        self.merged_dic = {}
        self.max_vocab = 255
        self.verbose = verbose
        self.regex = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""

    def train(self, file):
        """
        Train BPE tokenizer on a file by:
        1. Reading the file
        2. Dividing into chunks using regex
        3. Collecting pair frequencies across all chunks
        4. Performing merges iteratively
        """
        with open(file, 'r', encoding='utf-8') as f:
            input_text = f.read()

        # Divide into chunks
        chunks = self.divide_chunks(input_text)

        # Convert chunks to token lists (but keep them separate to respect boundaries)
        chunk_tokens = []
        total_tokens = 0
        for chunk in chunks:
            tokens = list(map(int, chunk.encode('utf-8')))
            chunk_tokens.append(tokens)
            total_tokens += len(tokens)

        if self.verbose:
            print(f"Total input tokens: {total_tokens}")

        # Initialize vocab with base bytes
        self.vocab = {idx: bytes([idx]) for idx in range(256)}

        # Perform merges
        for merge_idx in range(self.no_of_merges):
            # Collect frequency statistics across all chunks
            freq = {}
            for tokens in chunk_tokens:
                for i in range(len(tokens) - 1):
                    tup = (tokens[i], tokens[i + 1])
                    freq[tup] = freq.get(tup, 0) + 1

            if not freq:
                if self.verbose:
                    print(f"No more pairs to merge. Stopped at {merge_idx} merges.")
                break

            # Find most frequent pair
            max_count_tup = max(freq, key=freq.get)
            self.max_vocab += 1
            self.merged_dic[max_count_tup] = self.max_vocab
            self.vocab[self.max_vocab] = self.vocab[max_count_tup[0]] + self.vocab[max_count_tup[1]]

            # Apply merge to all chunks
            new_chunk_tokens = []
            total_new_tokens = 0
            for tokens in chunk_tokens:
                new_tokens = []
                i = 0
                while i < len(tokens):
                    if i < len(tokens) - 1 and tokens[i] == max_count_tup[0] and tokens[i + 1] == max_count_tup[1]:
                        new_tokens.append(self.max_vocab)
                        i += 2
                    else:
                        new_tokens.append(tokens[i])
                        i += 1
                new_chunk_tokens.append(new_tokens)
                total_new_tokens += len(new_tokens)

            chunk_tokens = new_chunk_tokens

            if self.verbose:
                print(f"Merge {merge_idx + 1}/{self.no_of_merges}: {max_count_tup} -> {self.max_vocab} "
                      f"(freq: {freq[max_count_tup]}, total tokens: {total_new_tokens})")

    def divide_chunks(self, input_text):
        """
        Divide input text into chunks using GPT-2 style regex pattern.
        Returns list of text chunks.
        """
        chunks = re.findall(self.regex, input_text)
        if self.verbose:
            print(f"Divided text into {len(chunks)} chunks")
        return chunks

    def _encode_chunk(self, chunk_bytes):
        """
        Internal method to encode a single chunk (list of bytes).
        Applies BPE merges iteratively.
        """
        input_tokens = chunk_bytes[:]

        while True:
            merged = False
            new_tokens = []
            i = 0

            while i < len(input_tokens):
                if i < len(input_tokens) - 1:
                    pair = (input_tokens[i], input_tokens[i+1])

                    if pair in self.merged_dic:
                        new_tokens.append(self.merged_dic[pair])
                        i += 2  # Skip both tokens in the pair
                        merged = True
                    else:
                        new_tokens.append(input_tokens[i])
                        i += 1
                else:
                    new_tokens.append(input_tokens[i])
                    i += 1

            input_tokens = new_tokens

            if not merged:
                break

        return input_tokens

    def encode(self, input_text):
        """
        Encode text to tokens by:
        1. Dividing text into chunks using regex
        2. Encoding each chunk separately
        3. Concatenating all encoded chunks
        """
        # Divide into chunks
        chunks = self.divide_chunks(input_text)

        # Track statistics
        original_length = len(input_text.encode('utf-8'))
        all_tokens = []

        # Encode each chunk
        for chunk in chunks:
            chunk_bytes = list(map(int, chunk.encode('utf-8')))
            encoded_chunk = self._encode_chunk(chunk_bytes)
            all_tokens.extend(encoded_chunk)

        final_length = len(all_tokens)
        if self.verbose:
            print(f"Tokens before encoding: {original_length}")
            print(f"Tokens after encoding: {final_length}")
            print(f"Compression ratio: {original_length/final_length:.2f}x")

        return all_tokens
        


    def decode(self, tokens):
        """
        Decode tokens back to text using stack-based recursive expansion.
        Similar to tokenization.ipynb implementation.
        """
        inverse_merge_dict = {v: k for k, v in self.merged_dic.items()}

        decoded_bytes = []

        for token in tokens:
            stack = [token]
            expanded = []

            while stack:
                current = stack.pop()

                if current in inverse_merge_dict:
                    left, right = inverse_merge_dict[current]
                    stack.append(right)
                    stack.append(left)
                else:
                    expanded.append(current)

            decoded_bytes.extend(expanded)

        decoded_string = bytes(decoded_bytes).decode('utf-8', errors='replace')

        if self.verbose:
            print(f"Decoded {len(tokens)} tokens to {len(decoded_bytes)} bytes")

        return decoded_string

    def save(self, file_path):
        """
        Save the trained tokenizer to a file.
        Saves: merged_dic, vocab, max_vocab
        """
        import pickle
        model_data = {
            'merged_dic': self.merged_dic,
            'vocab': self.vocab,
            'max_vocab': self.max_vocab,
            'no_of_merges': self.no_of_merges
        }
        with open(file_path, 'wb') as f:
            pickle.dump(model_data, f)
        if self.verbose:
            print(f"Tokenizer saved to {file_path}")

    def load(self, file_path):
        """
        Load a trained tokenizer from a file.
        """
        import pickle
        with open(file_path, 'rb') as f:
            model_data = pickle.load(f)
        self.merged_dic = model_data['merged_dic']
        self.vocab = model_data['vocab']
        self.max_vocab = model_data['max_vocab']
        self.no_of_merges = model_data['no_of_merges']
        if self.verbose:
            print(f"Tokenizer loaded from {file_path}")
            print(f"Vocab size: {len(self.vocab)}, Merges: {len(self.merged_dic)}")



# if __name__ == "__main__":
#     """
#     Demo script showing how to use the BasicTokenizer
#     """
#     print("="*60)
#     print("CHUNK-BASED BPE TOKENIZER DEMO")
#     print("="*60)

#     # Training with verbose mode
#     print("\n" + "="*60)
#     print("STEP 1: TRAINING")
#     print("="*60)
#     tokenizer = BasicTokenizer(num_merges=100, verbose=True)
#     tokenizer.train('input.txt')
#     print(f"\nTraining complete!")
#     print(f"Vocabulary size: {len(tokenizer.vocab)}")
#     print(f"Number of merges: {len(tokenizer.merged_dic)}")

#     # Save the tokenizer
#     print("\n" + "="*60)
#     print("STEP 2: SAVING TOKENIZER")
#     print("="*60)
#     tokenizer.save('tokenizer.pkl')

#     # Test encoding
#     print("\n" + "="*60)
#     print("STEP 3: ENCODING TEXT")
#     print("="*60)
#     test_text = "Hello, this is a test of the tokenizer!"
#     print(f"Text: '{test_text}'")
#     encoded = tokenizer.encode(test_text)
#     print(f"Encoded tokens: {encoded[:20]}..." if len(encoded) > 20 else f"Encoded tokens: {encoded}")

#     # Test decoding
#     print("\n" + "="*60)
#     print("STEP 4: DECODING TOKENS")
#     print("="*60)
#     decoded = tokenizer.decode(encoded)
#     print(f"Decoded: '{decoded}'")
#     print(f"Match: {'✓ SUCCESS' if decoded == test_text else '✗ FAILED'}")

#     # Load tokenizer (demo)
#     print("\n" + "="*60)
#     print("STEP 5: LOADING TOKENIZER")
#     print("="*60)
#     new_tokenizer = BasicTokenizer(num_merges=100, verbose=False)
#     new_tokenizer.load('tokenizer.pkl')

#     # Test with loaded tokenizer
#     test_text2 = "Unicode programmers worldwide"
#     print(f"\nTest with loaded tokenizer: '{test_text2}'")
#     encoded2 = new_tokenizer.encode(test_text2)
#     decoded2 = new_tokenizer.decode(encoded2)
#     print(f"Encoded length: {len(encoded2)}")
#     print(f"Decoded: '{decoded2}'")
#     print(f"Match: {'✓' if decoded2 == test_text2 else '✗'}")


#     # match this

import tiktoken
enc = tiktoken.get_encoding("cl100k_base") # this is the GPT-4 tokenizer
ids = enc.encode("hello world!!!? (안녕하세요!) lol123 😉")
text = enc.decode(ids) # get the same text back
print(text)
print(enc._mergeable_ranks)