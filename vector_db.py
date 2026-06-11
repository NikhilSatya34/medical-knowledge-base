"""
Vector Database
FAISS-based vector storage for fast semantic search
Manages embeddings and similarity matching
"""

import numpy as np
import faiss
from typing import List, Dict, Tuple
from pathlib import Path
import json


class VectorDatabase:
    """
    Vector database using FAISS for fast similarity search
    Stores embeddings and metadata for medical Q&A
    """
    
    def __init__(self, embedding_dimension: int = 384):
        """
        Initialize vector database
        
        Args:
            embedding_dimension: Dimension of embeddings (default: 384 for MiniLM)
        """
        self.embedding_dim = embedding_dimension
        self.index = faiss.IndexFlatL2(embedding_dimension)  # L2 distance
        self.metadata = []  # Store Q&A metadata
        self.id_to_qa = {}  # Map ID to Q&A pair
        
        print(f"✅ Vector Database initialized")
        print(f"   Embedding dimension: {embedding_dimension}")
        print(f"   Index type: IndexFlatL2")
    
    def add_embeddings(self, embeddings: np.ndarray, metadata_list: List[Dict]) -> int:
        """
        Add embeddings to vector database
        
        Args:
            embeddings: Array of embedding vectors (N x D)
            metadata_list: List of metadata dictionaries
            
        Returns:
            Number of vectors added
        """
        if embeddings.shape[1] != self.embedding_dim:
            raise ValueError(
                f"Embedding dimension mismatch: "
                f"expected {self.embedding_dim}, got {embeddings.shape[1]}"
            )
        
        num_vectors = embeddings.shape[0]
        start_id = len(self.metadata)
        
        print(f"➕ Adding {num_vectors} embeddings to database...")
        
        # Add embeddings to FAISS index
        self.index.add(embeddings.astype('float32'))
        
        # Store metadata
        for i, metadata in enumerate(metadata_list):
            metadata['id'] = start_id + i
            self.metadata.append(metadata)
            self.id_to_qa[start_id + i] = metadata
        
        print(f"✅ Added {num_vectors} embeddings successfully")
        print(f"   Total vectors in DB: {self.index.ntotal}")
        
        return num_vectors
    
    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[Dict]:
        """
        Search for similar embeddings
        
        Args:
            query_embedding: Query embedding vector
            k: Number of top results to return
            
        Returns:
            List of similar Q&A pairs with scores
        """
        if self.index.ntotal == 0:
            return []
        
        # Ensure correct shape
        query_embedding = query_embedding.reshape(1, -1).astype('float32')
        
        # Search in FAISS
        distances, indices = self.index.search(query_embedding, min(k, self.index.ntotal))
        
        results = []
        for distance, idx in zip(distances[0], indices[0]):
            if idx == -1:  # Invalid index
                continue
            
            # Convert L2 distance to similarity (lower distance = higher similarity)
            similarity = 1 / (1 + distance)  # Normalize to 0-1
            
            metadata = self.metadata[idx].copy()
            metadata['similarity_score'] = float(similarity)
            metadata['distance'] = float(distance)
            
            results.append(metadata)
        
        return results
    
    def search_with_threshold(self, query_embedding: np.ndarray, 
                            threshold: float = 0.5, k: int = 10) -> List[Dict]:
        """
        Search with similarity threshold
        
        Args:
            query_embedding: Query embedding vector
            threshold: Minimum similarity score (0-1)
            k: Maximum number of results
            
        Returns:
            List of results above threshold
        """
        results = self.search(query_embedding, k=k)
        
        # Filter by threshold
        filtered_results = [r for r in results if r['similarity_score'] >= threshold]
        
        return filtered_results
    
    def update_embedding(self, index_id: int, new_embedding: np.ndarray, metadata: Dict):
        """
        Update an embedding in the database
        
        Args:
            index_id: ID of the embedding to update
            new_embedding: New embedding vector
            metadata: Updated metadata
        """
        if index_id >= len(self.metadata):
            raise IndexError(f"Index {index_id} out of range")
        
        # Reconstruct index (FAISS doesn't support direct updates)
        all_embeddings = faiss.vector_to_array(self.index.reconstruction_n)
        all_embeddings[index_id] = new_embedding.astype('float32')
        
        self.index = faiss.IndexFlatL2(self.embedding_dim)
        self.index.add(all_embeddings)
        
        # Update metadata
        metadata['id'] = index_id
        self.metadata[index_id] = metadata
        self.id_to_qa[index_id] = metadata
        
        print(f"✅ Updated embedding at index {index_id}")
    
    def delete_embedding(self, index_id: int):
        """
        Mark an embedding as deleted (soft delete)
        
        Args:
            index_id: ID of the embedding to delete
        """
        if index_id >= len(self.metadata):
            raise IndexError(f"Index {index_id} out of range")
        
        # Mark as deleted in metadata
        self.metadata[index_id]['deleted'] = True
        self.id_to_qa[index_id]['deleted'] = True
        
        print(f"✅ Marked embedding {index_id} as deleted")
    
    def save_database(self, filepath: str):
        """
        Save vector database to disk
        
        Args:
            filepath: Path to save database
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, str(filepath / "faiss_index.bin"))
        
        # Save metadata
        with open(filepath / "metadata.json", 'w') as f:
            json.dump(self.metadata, f, indent=2)
        
        print(f"✅ Database saved to {filepath}")
    
    def load_database(self, filepath: str):
        """
        Load vector database from disk
        
        Args:
            filepath: Path to load database from
        """
        filepath = Path(filepath)
        
        # Load FAISS index
        self.index = faiss.read_index(str(filepath / "faiss_index.bin"))
        
        # Load metadata
        with open(filepath / "metadata.json", 'r') as f:
            self.metadata = json.load(f)
        
        # Rebuild ID mapping
        self.id_to_qa = {m['id']: m for m in self.metadata}
        
        print(f"✅ Database loaded from {filepath}")
        print(f"   Total vectors: {self.index.ntotal}")
    
    def get_statistics(self) -> Dict:
        """Get database statistics"""
        total_vectors = self.index.ntotal
        active_vectors = len([m for m in self.metadata if not m.get('deleted', False)])
        
        return {
            'total_vectors': total_vectors,
            'active_vectors': active_vectors,
            'deleted_vectors': total_vectors - active_vectors,
            'embedding_dimension': self.embedding_dim,
            'index_type': 'IndexFlatL2'
        }
    
    def reset_database(self):
        """Reset the database (clear all data)"""
        self.index = faiss.IndexFlatL2(self.embedding_dim)
        self.metadata = []
        self.id_to_qa = {}
        
        print("✅ Database reset")
    
    def batch_search(self, query_embeddings: np.ndarray, k: int = 5) -> List[List[Dict]]:
        """
        Search multiple queries at once
        
        Args:
            query_embeddings: Array of query embeddings
            k: Number of top results per query
            
        Returns:
            List of result lists
        """
        query_embeddings = query_embeddings.astype('float32')
        distances, indices = self.index.search(query_embeddings, k)
        
        all_results = []
        
        for distance_row, indices_row in zip(distances, indices):
            results = []
            for distance, idx in zip(distance_row, indices_row):
                if idx == -1:
                    continue
                
                similarity = 1 / (1 + distance)
                metadata = self.metadata[idx].copy()
                metadata['similarity_score'] = float(similarity)
                results.append(metadata)
            
            all_results.append(results)
        
        return all_results


# Example usage
if __name__ == "__main__":
    print("🏢 Vector Database Example\n")
    print("="*70)
    
    # Initialize database
    db = VectorDatabase(embedding_dimension=384)
    
    # Create sample embeddings
    num_samples = 100
    embeddings = np.random.randn(num_samples, 384).astype('float32')
    
    # Create sample metadata
    metadata = [
        {
            'question': f'Medical question {i}',
            'answer': f'Medical answer {i}',
            'source': 'test_source',
            'confidence': 0.9
        }
        for i in range(num_samples)
    ]
    
    # Add to database
    print("\n📚 Adding embeddings to database...")
    db.add_embeddings(embeddings, metadata)
    
    # Get statistics
    print("\n📊 Database Statistics:")
    stats = db.get_statistics()
    for key, value in stats.items():
        print(f"  {key}: {value}")
    
    # Search
    print("\n🔍 Searching for similar items...")
    query = np.random.randn(384).astype('float32')
    results = db.search(query, k=5)
    
    print(f"Top 5 results:")
    for i, result in enumerate(results, 1):
        print(f"  {i}. Question: {result['question']}")
        print(f"     Similarity: {result['similarity_score']:.4f}")
    
    print("\n" + "="*70)
