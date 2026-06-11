"""
Embedding Model
Generates vector embeddings from medical text
Uses Sentence Transformers for semantic understanding
"""

import numpy as np
from typing import List, Union
import pickle
from pathlib import Path


class EmbeddingModel:
    """
    Generates embeddings for text using Sentence Transformers
    Converts text to vectors for semantic search
    """
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize embedding model
        
        Args:
            model_name: Sentence Transformer model name
        """
        print(f"📥 Loading embedding model: {model_name}...")
        
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            print(f"✅ Model loaded successfully!")
            print(f"   Embedding dimension: {self.embedding_dim}")
        except ImportError:
            print("⚠️ sentence-transformers not installed")
            print("   Installing: pip install sentence-transformers")
            raise
    
    def encode_text(self, text: Union[str, List[str]]) -> np.ndarray:
        """
        Convert text to embedding vector(s)
        
        Args:
            text: Single text or list of texts
            
        Returns:
            Embedding vector(s) as numpy array
        """
        if isinstance(text, str):
            # Single text
            embedding = self.model.encode(text, convert_to_numpy=True)
            return embedding
        else:
            # Multiple texts
            embeddings = self.model.encode(text, convert_to_numpy=True)
            return embeddings
    
    def encode_batch(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Encode large batch of texts efficiently
        
        Args:
            texts: List of texts to encode
            batch_size: Batch size for processing
            
        Returns:
            Array of embeddings
        """
        print(f"📊 Encoding {len(texts)} texts in batches of {batch_size}...")
        
        embeddings = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            convert_to_numpy=True
        )
        
        print(f"✅ Encoding complete! Shape: {embeddings.shape}")
        return embeddings
    
    def get_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """
        Calculate cosine similarity between two embeddings
        
        Args:
            embedding1: First embedding vector
            embedding2: Second embedding vector
            
        Returns:
            Similarity score (0-1)
        """
        from sklearn.metrics.pairwise import cosine_similarity
        
        similarity = cosine_similarity(
            embedding1.reshape(1, -1),
            embedding2.reshape(1, -1)
        )[0][0]
        
        return float(similarity)
    
    def get_batch_similarities(self, embedding1: np.ndarray, embeddings2: np.ndarray) -> np.ndarray:
        """
        Calculate similarity between one embedding and multiple embeddings
        
        Args:
            embedding1: Query embedding vector
            embeddings2: Array of embedding vectors
            
        Returns:
            Array of similarity scores
        """
        from sklearn.metrics.pairwise import cosine_similarity
        
        similarities = cosine_similarity(
            embedding1.reshape(1, -1),
            embeddings2
        )[0]
        
        return similarities
    
    def save_embeddings(self, embeddings: np.ndarray, filepath: str):
        """
        Save embeddings to file
        
        Args:
            embeddings: Array of embeddings
            filepath: Path to save file
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        np.save(filepath, embeddings)
        print(f"✅ Embeddings saved to {filepath}")
    
    def load_embeddings(self, filepath: str) -> np.ndarray:
        """
        Load embeddings from file
        
        Args:
            filepath: Path to embeddings file
            
        Returns:
            Array of embeddings
        """
        embeddings = np.load(filepath)
        print(f"✅ Loaded {len(embeddings)} embeddings from {filepath}")
        return embeddings
    
    def get_embedding_info(self) -> dict:
        """Get information about the embedding model"""
        return {
            'model_name': self.model.get_name(),
            'embedding_dimension': self.embedding_dim,
            'max_seq_length': self.model.get_max_seq_length(),
            'pooling_mode': 'mean'
        }


# Example usage
if __name__ == "__main__":
    # Initialize embedding model
    print("🤖 Embedding Model Example\n")
    print("="*70)
    
    embedder = EmbeddingModel("all-MiniLM-L6-v2")
    
    # Get model info
    info = embedder.get_embedding_info()
    print(f"\n📊 Model Information:")
    print(f"  - Model: {info['model_name']}")
    print(f"  - Embedding Dimension: {info['embedding_dimension']}")
    print(f"  - Max Sequence Length: {info['max_seq_length']}")
    
    # Single text embedding
    print("\n" + "="*70)
    print("📝 Example 1: Single Text Embedding")
    print("="*70)
    
    text = "What is diabetes and how is it treated?"
    embedding = embedder.encode_text(text)
    
    print(f"Text: {text}")
    print(f"Embedding shape: {embedding.shape}")
    print(f"First 5 values: {embedding[:5]}")
    
    # Multiple text embeddings
    print("\n" + "="*70)
    print("📝 Example 2: Multiple Text Embeddings")
    print("="*70)
    
    texts = [
        "What is diabetes?",
        "How is heart disease treated?",
        "What are cancer symptoms?"
    ]
    
    embeddings = embedder.encode_text(texts)
    print(f"Number of texts: {len(texts)}")
    print(f"Embeddings shape: {embeddings.shape}")
    
    # Similarity calculation
    print("\n" + "="*70)
    print("🔍 Example 3: Similarity Calculation")
    print("="*70)
    
    query = "What is diabetes?"
    query_embedding = embedder.encode_text(query)
    
    texts_to_compare = [
        "What is diabetes?",
        "How is diabetes treated?",
        "What is heart disease?"
    ]
    
    compare_embeddings = embedder.encode_text(texts_to_compare)
    similarities = embedder.get_batch_similarities(query_embedding, compare_embeddings)
    
    print(f"Query: {query}\n")
    for text, similarity in zip(texts_to_compare, similarities):
        print(f"  - {text}")
        print(f"    Similarity: {similarity:.4f}")
    
    print("\n" + "="*70)
