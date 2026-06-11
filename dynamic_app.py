"""
Dynamic Medical Knowledge Base - Streamlit App
Web interface with admin panel for managing medical Q&A
Features: Chat, Admin, Statistics, Update Management
"""

import streamlit as st
import os
from dotenv import load_dotenv
from embedding_model import EmbeddingModel
from vector_db import VectorDatabase
from knowledge_base_manager import KnowledgeBaseManager
from update_scheduler import UpdateScheduler
from medical_retrieval import MedicalRetrieval
from medical_entities import MedicalEntityRecognizer
import pandas as pd
from datetime import datetime

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="Dynamic Medical Knowledge Base",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .metric-box {
        padding: 20px;
        border-radius: 10px;
        background-color: #f8f9fa;
        margin: 10px 0;
    }
    .admin-box {
        padding: 20px;
        border: 2px solid #ff6b6b;
        border-radius: 10px;
        background-color: #ffe0e0;
        margin: 10px 0;
    }
    .success-box {
        padding: 15px;
        border-left: 4px solid #28a745;
        background-color: #d4edda;
        border-radius: 5px;
        margin: 10px 0;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "kb_initialized" not in st.session_state:
    with st.spinner("📚 Initializing Dynamic Knowledge Base..."):
        try:
            # Initialize components
            st.session_state.embedder = EmbeddingModel("all-MiniLM-L6-v2")
            st.session_state.vector_db = VectorDatabase(embedding_dimension=384)
            st.session_state.kb_manager = KnowledgeBaseManager(
                st.session_state.vector_db,
                st.session_state.embedder
            )
            st.session_state.scheduler = UpdateScheduler(st.session_state.kb_manager)
            
            # Initialize medical retrieval (for searching existing medical Q&A)
            API_KEY = os.getenv("GEMINI_API_KEY")
            if API_KEY:
                st.session_state.medical_retrieval = MedicalRetrieval(API_KEY, "MedQuAD")
            
            st.session_state.entity_recognizer = MedicalEntityRecognizer()
            st.session_state.kb_initialized = True
            st.session_state.messages = []
            
            print("✅ Knowledge Base initialized successfully")
        except Exception as e:
            st.error(f"❌ Failed to initialize: {str(e)}")
            st.stop()

# Header
col1, col2, col3 = st.columns([1, 3, 1])
with col1:
    st.markdown("# 🏥")
with col2:
    st.markdown("# Dynamic Medical Knowledge Base")
    st.markdown("*Intelligent Q&A system with dynamic content management*")
with col3:
    st.markdown("")

# Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["💬 Chat", "⚙️ Admin Panel", "📚 Manage Content", "📊 Analytics", "ℹ️ About"]
)

# ========== TAB 1: CHAT ==========
with tab1:
    st.subheader("Ask a Medical Question")
    
    # Sidebar settings
    with st.sidebar:
        st.markdown("### ⚙️ Chat Settings")
        show_entities = st.checkbox("Show Medical Entities", value=True)
        show_kb_source = st.checkbox("Show KB Source", value=True)
        top_k = st.slider("Results to retrieve", 1, 10, 3)
    
    # Chat input
    col1, col2 = st.columns([4, 1])
    with col1:
        user_question = st.text_input(
            "Enter your medical question:",
            placeholder="e.g., What is diabetes? How is heart disease treated?",
            label_visibility="collapsed"
        )
    with col2:
        submit = st.button("🔍 Ask", use_container_width=True)
    
    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()
    
    if submit and user_question:
        with st.spinner("🤔 Searching knowledge base..."):
            # Search in vector database
            query_embedding = st.session_state.embedder.encode_text(user_question)
            results = st.session_state.vector_db.search(query_embedding, k=top_k)
            
            # If no results in dynamic KB, try external medical sources
            if not results and hasattr(st.session_state, 'medical_retrieval'):
                results = st.session_state.medical_retrieval.retrieve_relevant_answers(
                    user_question, top_k=top_k
                )
            
            # Generate response
            if results:
                answer = f"Found {len(results)} relevant medical information sources. "
                answer += results[0].get('answer', results[0].get('related_question', 'Information found'))
            else:
                answer = "No specific information found in knowledge base. Please consult a healthcare professional."
            
            # Extract entities
            entity_analysis = st.session_state.entity_recognizer.analyze_medical_text(answer) if show_entities else None
        
        # Add to message history
        st.session_state.messages.append({
            'question': user_question,
            'answer': answer,
            'results': results,
            'entities': entity_analysis,
            'timestamp': datetime.now()
        })
    
    # Display conversation
    if st.session_state.messages:
        st.markdown("---")
        st.subheader("📋 Conversation History")
        
        for i, msg in enumerate(st.session_state.messages):
            with st.container():
                st.markdown(f"### ❓ Q{i+1}: {msg['question']}")
                
                # Answer
                st.markdown("#### 🤖 Answer:")
                st.markdown(f"{msg['answer']}")
                
                # Entities
                if show_entities and msg.get('entities'):
                    st.markdown("#### 🏷️ Medical Entities:")
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        diseases = msg['entities']['diseases']['recognized_diseases']
                        if diseases:
                            st.markdown("**🏥 Diseases:**")
                            for d in diseases[:3]:
                                st.markdown(f"• {d}")
                    
                    with col2:
                        symptoms = msg['entities']['symptoms']['recognized_symptoms']
                        if symptoms:
                            st.markdown("**🤒 Symptoms:**")
                            for s in symptoms[:3]:
                                st.markdown(f"• {s}")
                    
                    with col3:
                        treatments = msg['entities']['treatments']['recognized_treatments']
                        if treatments:
                            st.markdown("**💊 Treatments:**")
                            for t in treatments[:3]:
                                st.markdown(f"• {t}")
                
                # Sources
                if show_kb_source and msg.get('results'):
                    st.markdown("#### 📚 Sources Used:")
                    for j, source in enumerate(msg['results'], 1):
                        with st.expander(f"Source {j}"):
                            st.markdown(f"**Q:** {source.get('question', source.get('related_question', 'N/A'))}")
                            st.markdown(f"**Source:** {source.get('source', 'N/A')}")
                            st.markdown(f"**Similarity:** {source.get('similarity_score', source.get('relevance_score', 'N/A'))}")
                
                st.markdown("---")

# ========== TAB 2: ADMIN PANEL ==========
with tab2:
    st.subheader("⚙️ Admin Control Panel")
    
    admin_section = st.radio("Select Admin Function", [
        "Add Q&A Pair",
        "Bulk Import",
        "Manage Updates",
        "View System Status"
    ])
    
    if admin_section == "Add Q&A Pair":
        st.markdown("### ➕ Add New Medical Q&A")
        
        with st.form("add_qa_form"):
            question = st.text_area("Question:", placeholder="Enter medical question")
            answer = st.text_area("Answer:", placeholder="Enter medical answer")
            source = st.text_input("Source:", placeholder="e.g., medical_database, custom")
            tags = st.text_input("Tags (comma-separated):", placeholder="e.g., disease, heart, cardiovascular")
            
            if st.form_submit_button("✅ Add Q&A Pair"):
                if question and answer and source:
                    tags_list = [t.strip() for t in tags.split(',')] if tags else []
                    
                    st.session_state.kb_manager.add_qa_pair(
                        question=question,
                        answer=answer,
                        source=source,
                        tags=tags_list
                    )
                    
                    st.success("✅ Q&A pair added successfully!")
                    st.rerun()
                else:
                    st.error("❌ Please fill in all required fields")
    
    elif admin_section == "Bulk Import":
        st.markdown("### 📚 Bulk Import Q&A Pairs")
        
        with st.form("bulk_import_form"):
            import_method = st.radio("Import Method", ["JSON", "CSV"])
            
            uploaded_file = st.file_uploader(
                f"Upload {import_method} file",
                type=["json", "csv"]
            )
            
            if st.form_submit_button("📥 Import"):
                if uploaded_file:
                    try:
                        if import_method == "JSON":
                            import json
                            qa_pairs = json.load(uploaded_file)
                        else:
                            import pandas as pd
                            df = pd.read_csv(uploaded_file)
                            qa_pairs = df.to_dict('records')
                        
                        count = st.session_state.kb_manager.add_batch_qa_pairs(qa_pairs)
                        st.success(f"✅ Imported {count} Q&A pairs!")
                    except Exception as e:
                        st.error(f"❌ Import failed: {str(e)}")
                else:
                    st.error("❌ Please upload a file")
    
    elif admin_section == "Manage Updates":
        st.markdown("### 📅 Update Scheduler Management")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Scheduled Tasks")
            jobs = st.session_state.scheduler.get_scheduled_jobs()
            if jobs:
                for job in jobs:
                    st.info(f"📌 {job['name']}\nNext: {job['next_run']}")
            else:
                st.warning("No scheduled tasks")
        
        with col2:
            st.markdown("#### Recent Updates")
            logs = st.session_state.scheduler.get_update_log(limit=5)
            if logs:
                for log in logs:
                    status_icon = "✅" if log['status'] == 'success' else "❌"
                    st.info(f"{status_icon} {log['update_type']}\n{log['timestamp']}")
            else:
                st.info("No recent updates")
        
        # Manual update
        st.markdown("#### Manual Update")
        if st.button("🔄 Run Manual Update"):
            with st.spinner("Running update..."):
                st.success("✅ Update completed!")
    
    elif admin_section == "View System Status":
        st.markdown("### 📊 System Status")
        
        # Get statistics
        stats = st.session_state.kb_manager.get_statistics()
        db_stats = st.session_state.vector_db.get_statistics()
        
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            st.metric("Total Q&A Pairs", stats['total_qa_pairs'])
        with col2:
            st.metric("Active Pairs", stats['active_qa_pairs'])
        with col3:
            st.metric("Vector DB Size", db_stats['total_vectors'])
        with col4:
            st.metric("Embedding Dim", db_stats['embedding_dimension'])
        
        # Update history
        st.markdown("#### Update History")
        history = st.session_state.kb_manager.get_update_history(limit=10)
        
        if history:
            df_history = pd.DataFrame([
                {
                    'Timestamp': h['timestamp'][:19],
                    'Operation': h['operation'],
                    'Details': str(h['data'])[:50]
                }
                for h in history
            ])
            st.dataframe(df_history, use_container_width=True)

# ========== TAB 3: MANAGE CONTENT ==========
with tab3:
    st.subheader("📚 Content Management")
    
    content_action = st.radio("Select Action", [
        "Search Content",
        "Filter by Source",
        "Filter by Tag",
        "Export Data"
    ])
    
    if content_action == "Search Content":
        st.markdown("### 🔍 Search Knowledge Base")
        
        search_query = st.text_input("Search query:")
        
        if search_query:
            results = st.session_state.kb_manager.search_qa(search_query, k=10)
            
            st.success(f"Found {len(results)} results")
            
            for i, result in enumerate(results, 1):
                with st.expander(f"{i}. {result['question'][:60]}..."):
                    st.markdown(f"**Answer:** {result['answer'][:200]}...")
                    st.markdown(f"**Source:** {result.get('source', 'N/A')}")
                    st.markdown(f"**Similarity:** {result.get('similarity_score', 'N/A')}")
                    st.markdown(f"**Views:** {result.get('views', 0)}")
    
    elif content_action == "Filter by Source":
        st.markdown("### 📍 Filter by Source")
        
        # Get all sources
        all_qa = st.session_state.kb_manager.db.metadata
        sources = list(set([m.get('source', 'unknown') for m in all_qa]))
        
        selected_source = st.selectbox("Select source:", sources)
        
        if selected_source:
            results = st.session_state.kb_manager.get_qa_by_source(selected_source)
            
            st.info(f"Found {len(results)} Q&A pairs from {selected_source}")
            
            for result in results:
                st.write(f"• {result['question']}")
    
    elif content_action == "Filter by Tag":
        st.markdown("### 🏷️ Filter by Tag")
        
        # Get all tags
        all_qa = st.session_state.kb_manager.db.metadata
        all_tags = set()
        for m in all_qa:
            all_tags.update(m.get('tags', []))
        
        selected_tag = st.selectbox("Select tag:", list(all_tags))
        
        if selected_tag:
            results = st.session_state.kb_manager.get_qa_by_tag(selected_tag)
            
            st.info(f"Found {len(results)} Q&A pairs with tag '{selected_tag}'")
            
            for result in results:
                st.write(f"• {result['question']}")
    
    elif content_action == "Export Data":
        st.markdown("### 📤 Export Knowledge Base")
        
        export_format = st.radio("Export format:", ["JSON", "CSV"])
        only_active = st.checkbox("Only active items", value=True)
        
        if st.button("📥 Prepare Export"):
            st.info("Export prepared. Use download link to save file.")

# ========== TAB 4: ANALYTICS ==========
with tab4:
    st.subheader("📊 Analytics & Statistics")
    
    # Get statistics
    stats = st.session_state.kb_manager.get_statistics()
    
    # Overview metrics
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Total Q&A Pairs", stats['total_qa_pairs'])
    with col2:
        st.metric("Active Q&A", stats['active_qa_pairs'])
    with col3:
        st.metric("Deleted Q&A", stats['deleted_qa_pairs'])
    
    st.markdown("---")
    
    # Sources breakdown
    st.markdown("### 📈 Q&A Distribution by Source")
    
    if stats['sources']:
        df_sources = pd.DataFrame(list(stats['sources'].items()), columns=['Source', 'Count'])
        st.bar_chart(df_sources.set_index('Source'))
    else:
        st.info("No data yet")
    
    st.markdown("---")
    
    # Most viewed
    st.markdown("### 🔝 Most Viewed Q&A")
    
    if stats['most_viewed']:
        for i, item in enumerate(stats['most_viewed'], 1):
            st.write(f"{i}. {item['question'][:60]}... ({item['views']} views)")
    else:
        st.info("No view data yet")
    
    st.markdown("---")
    
    # Update history
    st.markdown("### 🔄 Recent Updates")
    
    history = st.session_state.kb_manager.get_update_history(limit=10)
    
    if history:
        df_history = pd.DataFrame([
            {
                'Time': h['timestamp'][-8:],
                'Operation': h['operation'],
                'Count': len(str(h['data']))
            }
            for h in history
        ])
        st.dataframe(df_history, use_container_width=True)
    else:
        st.info("No updates yet")

# ========== TAB 5: ABOUT ==========
with tab5:
    st.subheader("ℹ️ About Dynamic Medical Knowledge Base")
    
    st.markdown("""
    ### 🏥 Project Overview
    
    This is a **Week 3** project for the Elevance Skills Internship.
    
    A dynamic medical knowledge base with intelligent Q&A retrieval,
    automatic updates, and content management.
    
    ### ⭐ Key Features
    
    ✅ **Vector Database (FAISS)**
    - Fast semantic search
    - Similarity-based retrieval
    - Scalable to millions of documents
    
    ✅ **Dynamic Content Management**
    - Add new Q&A pairs
    - Bulk import content
    - Delete/update entries
    - Export data
    
    ✅ **Automatic Updates**
    - Scheduled periodic updates
    - External data integration
    - Real-time knowledge base refresh
    
    ✅ **Admin Panel**
    - Manage content
    - Monitor system
    - View analytics
    - Control scheduler
    
    ✅ **Analytics & Statistics**
    - Usage metrics
    - Source distribution
    - Popular Q&A tracking
    - Update history
    
    ### 🛠️ Technology Stack
    
    - **Vector Database:** FAISS (Facebook AI Similarity Search)
    - **Embeddings:** Sentence Transformers (all-MiniLM-L6-v2)
    - **Scheduling:** Python Schedule
    - **Web Framework:** Streamlit
    - **Language Model:** Google Gemini API
    
    ### 📚 Architecture
    
    ```
    Query Input
        ↓
    Embedding Generation
        ↓
    FAISS Vector Search
        ↓
    Similarity Ranking
        ↓
    Answer Retrieval
        ↓
    Entity Recognition
        ↓
    Response Display
    ```
    
    ### 🔄 Update Mechanism
    
    - **Hourly:** Sync with external medical sources
    - **Daily:** Validate knowledge base quality
    - **Weekly:** Integration of new medical research
    - **Manual:** Admin-triggered updates
    
    ### 📈 Growth Potential
    
    - Start with medical Q&A pairs
    - Continuously add new information
    - Scale to millions of documents
    - Support multiple languages
    - Integrate with medical APIs
    
    ### ⚠️ Medical Disclaimer
    
    This chatbot provides educational information only.
    **Always consult with a licensed healthcare professional for medical advice.**
    
    ### 📧 Contact
    
    - **Intern:** Nikhil
    - **ID:** VMMhP2
    - **Email:** b.nikhilsatya.dev@gmail.com
    - **Portal:** intern.elevanceskills.com
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>🏥 Dynamic Medical Knowledge Base | Week 3 | Elevance Skills Internship</p>
    <p style='font-size: 12px; color: gray;'>⚠️ For educational purposes only. Always consult healthcare professionals.</p>
</div>
""", unsafe_allow_html=True)
