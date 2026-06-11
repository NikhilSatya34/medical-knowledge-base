"""
Knowledge Base Manager
Manages dynamic content: add, update, delete medical Q&A
Handles embeddings and vector database updates
"""

from typing import Dict, List, Optional
from datetime import datetime
import json
from pathlib import Path


class KnowledgeBaseManager:
    """
    Manages dynamic knowledge base operations
    Add, update, delete medical Q&A pairs
    """
    
    def __init__(self, vector_db, embedding_model):
        """
        Initialize knowledge base manager
        
        Args:
            vector_db: VectorDatabase instance
            embedding_model: EmbeddingModel instance
        """
        self.db = vector_db
        self.embedder = embedding_model
        self.update_history = []
        self.content_metadata = {}
        
        print("✅ Knowledge Base Manager initialized")
    
    def add_qa_pair(self, question: str, answer: str, source: str, 
                   tags: List[str] = None) -> Dict:
        """
        Add a new Q&A pair to knowledge base
        
        Args:
            question: Medical question
            answer: Medical answer
            source: Source of information
            tags: Optional tags (diseases, symptoms, etc.)
            
        Returns:
            Metadata of added Q&A pair
        """
        print(f"\n➕ Adding new Q&A pair...")
        
        # Generate embedding
        embedding = self.embedder.encode_text(question)
        
        # Create metadata
        metadata = {
            'question': question,
            'answer': answer,
            'source': source,
            'tags': tags or [],
            'date_added': datetime.now().isoformat(),
            'date_modified': datetime.now().isoformat(),
            'status': 'active',
            'content_type': 'medical_qa',
            'confidence': 0.95,
            'views': 0,
            'helpful_count': 0
        }
        
        # Add to vector database
        self.db.add_embeddings(embedding.reshape(1, -1), [metadata])
        
        # Record update
        self._record_update('add', metadata)
        
        print(f"✅ Added Q&A pair")
        print(f"   Q: {question[:60]}...")
        print(f"   Source: {source}")
        
        return metadata
    
    def add_batch_qa_pairs(self, qa_pairs: List[Dict]) -> int:
        """
        Add multiple Q&A pairs at once
        
        Args:
            qa_pairs: List of Q&A pair dictionaries
                     Each should have 'question', 'answer', 'source'
            
        Returns:
            Number of pairs added
        """
        print(f"\n📚 Adding {len(qa_pairs)} Q&A pairs in batch...")
        
        questions = [pair['question'] for pair in qa_pairs]
        
        # Generate embeddings in batch
        embeddings = self.embedder.encode_batch(questions)
        
        # Create metadata for each pair
        metadata_list = []
        for i, pair in enumerate(qa_pairs):
            metadata = {
                'question': pair['question'],
                'answer': pair['answer'],
                'source': pair.get('source', 'batch_import'),
                'tags': pair.get('tags', []),
                'date_added': datetime.now().isoformat(),
                'date_modified': datetime.now().isoformat(),
                'status': 'active',
                'content_type': 'medical_qa',
                'confidence': pair.get('confidence', 0.95),
                'views': 0,
                'helpful_count': 0
            }
            metadata_list.append(metadata)
        
        # Add all to vector database
        self.db.add_embeddings(embeddings, metadata_list)
        
        # Record update
        self._record_update('batch_add', {'count': len(qa_pairs), 'source': 'batch_import'})
        
        print(f"✅ Successfully added {len(qa_pairs)} Q&A pairs")
        
        return len(qa_pairs)
    
    def update_qa_pair(self, index_id: int, **kwargs) -> Dict:
        """
        Update an existing Q&A pair
        
        Args:
            index_id: Index ID of the Q&A pair to update
            **kwargs: Fields to update (question, answer, source, etc.)
            
        Returns:
            Updated metadata
        """
        print(f"\n✏️ Updating Q&A pair {index_id}...")
        
        # Get current metadata
        current_metadata = self.db.metadata[index_id].copy()
        
        # Update fields
        for key, value in kwargs.items():
            if key in current_metadata:
                current_metadata[key] = value
        
        current_metadata['date_modified'] = datetime.now().isoformat()
        
        # If question changed, regenerate embedding
        if 'question' in kwargs:
            new_embedding = self.embedder.encode_text(kwargs['question'])
            self.db.update_embedding(index_id, new_embedding, current_metadata)
        else:
            self.db.metadata[index_id] = current_metadata
            self.db.id_to_qa[index_id] = current_metadata
        
        # Record update
        self._record_update('update', current_metadata)
        
        print(f"✅ Updated Q&A pair {index_id}")
        
        return current_metadata
    
    def delete_qa_pair(self, index_id: int, reason: str = "No reason provided") -> bool:
        """
        Delete a Q&A pair (soft delete)
        
        Args:
            index_id: Index ID of the Q&A pair to delete
            reason: Reason for deletion
            
        Returns:
            True if successful
        """
        print(f"\n🗑️ Deleting Q&A pair {index_id}...")
        
        try:
            self.db.delete_embedding(index_id)
            
            # Record deletion reason
            self.db.metadata[index_id]['deleted_reason'] = reason
            self.db.metadata[index_id]['date_deleted'] = datetime.now().isoformat()
            
            # Record update
            self._record_update('delete', {
                'index_id': index_id,
                'reason': reason
            })
            
            print(f"✅ Deleted Q&A pair {index_id}")
            return True
        except Exception as e:
            print(f"❌ Error deleting Q&A pair: {str(e)}")
            return False
    
    def search_qa(self, query: str, k: int = 5) -> List[Dict]:
        """
        Search for relevant Q&A pairs
        
        Args:
            query: Search query
            k: Number of results
            
        Returns:
            List of relevant Q&A pairs
        """
        # Generate embedding for query
        query_embedding = self.embedder.encode_text(query)
        
        # Search in vector database
        results = self.db.search(query_embedding, k=k)
        
        # Filter out deleted items
        results = [r for r in results if not r.get('deleted', False)]
        
        # Update view count
        for result in results:
            if 'id' in result:
                self.db.metadata[result['id']]['views'] += 1
        
        return results
    
    def get_qa_by_tag(self, tag: str) -> List[Dict]:
        """
        Get all Q&A pairs with specific tag
        
        Args:
            tag: Tag to search for
            
        Returns:
            List of Q&A pairs with the tag
        """
        results = [
            m for m in self.db.metadata
            if tag in m.get('tags', []) and not m.get('deleted', False)
        ]
        
        print(f"📎 Found {len(results)} Q&A pairs with tag '{tag}'")
        return results
    
    def get_qa_by_source(self, source: str) -> List[Dict]:
        """
        Get all Q&A pairs from specific source
        
        Args:
            source: Source to search for
            
        Returns:
            List of Q&A pairs from the source
        """
        results = [
            m for m in self.db.metadata
            if m.get('source') == source and not m.get('deleted', False)
        ]
        
        print(f"📚 Found {len(results)} Q&A pairs from source '{source}'")
        return results
    
    def get_statistics(self) -> Dict:
        """Get knowledge base statistics"""
        total_qa = len(self.db.metadata)
        active_qa = len([m for m in self.db.metadata if not m.get('deleted', False)])
        deleted_qa = total_qa - active_qa
        
        # Get top sources
        sources = {}
        for m in self.db.metadata:
            if not m.get('deleted', False):
                source = m.get('source', 'unknown')
                sources[source] = sources.get(source, 0) + 1
        
        # Get most viewed
        most_viewed = sorted(
            [m for m in self.db.metadata if not m.get('deleted', False)],
            key=lambda x: x.get('views', 0),
            reverse=True
        )[:5]
        
        return {
            'total_qa_pairs': total_qa,
            'active_qa_pairs': active_qa,
            'deleted_qa_pairs': deleted_qa,
            'sources': sources,
            'most_viewed': [
                {'question': m['question'], 'views': m['views']}
                for m in most_viewed
            ],
            'total_updates': len(self.update_history),
            'embedding_dimension': self.embedder.embedding_dim
        }
    
    def _record_update(self, operation: str, data: Dict):
        """
        Record an update in history
        
        Args:
            operation: Type of operation (add, update, delete, etc.)
            data: Operation data
        """
        update_record = {
            'timestamp': datetime.now().isoformat(),
            'operation': operation,
            'data': data
        }
        
        self.update_history.append(update_record)
    
    def get_update_history(self, limit: int = 10) -> List[Dict]:
        """
        Get recent update history
        
        Args:
            limit: Number of records to return
            
        Returns:
            List of update records
        """
        return self.update_history[-limit:]
    
    def export_qa_pairs(self, filepath: str, only_active: bool = True):
        """
        Export Q&A pairs to JSON file
        
        Args:
            filepath: Path to export file
            only_active: Export only active (not deleted) pairs
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        if only_active:
            qa_pairs = [m for m in self.db.metadata if not m.get('deleted', False)]
        else:
            qa_pairs = self.db.metadata
        
        with open(filepath, 'w') as f:
            json.dump(qa_pairs, f, indent=2)
        
        print(f"✅ Exported {len(qa_pairs)} Q&A pairs to {filepath}")
    
    def import_qa_pairs(self, filepath: str) -> int:
        """
        Import Q&A pairs from JSON file
        
        Args:
            filepath: Path to import file
            
        Returns:
            Number of pairs imported
        """
        filepath = Path(filepath)
        
        with open(filepath, 'r') as f:
            qa_pairs = json.load(f)
        
        # Import pairs
        count = self.add_batch_qa_pairs(qa_pairs)
        
        print(f"✅ Imported {count} Q&A pairs from {filepath}")
        return count


# Example usage
if __name__ == "__main__":
    from embedding_model import EmbeddingModel
    from vector_db import VectorDatabase
    
    print("📚 Knowledge Base Manager Example\n")
    print("="*70)
    
    # Initialize components
    embedder = EmbeddingModel()
    db = VectorDatabase(embedding_dimension=384)
    manager = KnowledgeBaseManager(db, embedder)
    
    # Add sample Q&A pairs
    print("\n➕ Adding sample Q&A pairs...")
    sample_qa = [
        {
            'question': 'What is diabetes?',
            'answer': 'Diabetes is a chronic condition...',
            'source': 'medical_database',
            'tags': ['disease', 'endocrine']
        },
        {
            'question': 'How is heart disease treated?',
            'answer': 'Heart disease treatment includes...',
            'source': 'medical_database',
            'tags': ['disease', 'cardiovascular']
        }
    ]
    
    manager.add_batch_qa_pairs(sample_qa)
    
    # Get statistics
    print("\n📊 Knowledge Base Statistics:")
    stats = manager.get_statistics()
    for key, value in stats.items():
        if isinstance(value, dict):
            print(f"  {key}: {len(value)} items")
        else:
            print(f"  {key}: {value}")
    
    print("\n" + "="*70)
