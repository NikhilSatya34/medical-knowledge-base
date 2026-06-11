"""
Update Scheduler
Periodic automatic updates of medical knowledge base
Integrates new medical information automatically
"""

import schedule
import threading
import time
from datetime import datetime
from typing import Callable, Dict, List
import json
from pathlib import Path


class UpdateScheduler:
    """
    Manages periodic updates of the knowledge base
    Can schedule tasks at specific times or intervals
    """
    
    def __init__(self, knowledge_base_manager):
        """
        Initialize update scheduler
        
        Args:
            knowledge_base_manager: KnowledgeBaseManager instance
        """
        self.kb_manager = knowledge_base_manager
        self.scheduler = schedule.Scheduler()
        self.is_running = False
        self.scheduler_thread = None
        self.update_log = []
        
        print("✅ Update Scheduler initialized")
    
    def schedule_daily_update(self, time_str: str, update_func: Callable):
        """
        Schedule daily update at specific time
        
        Args:
            time_str: Time in HH:MM format (e.g., "10:30")
            update_func: Function to call for update
        """
        job = self.scheduler.every().day.at(time_str).do(
            self._execute_update,
            update_func,
            'daily'
        )
        
        print(f"✅ Scheduled daily update at {time_str}")
        return job
    
    def schedule_hourly_update(self, update_func: Callable):
        """
        Schedule hourly update
        
        Args:
            update_func: Function to call for update
        """
        job = self.scheduler.every().hour.do(
            self._execute_update,
            update_func,
            'hourly'
        )
        
        print("✅ Scheduled hourly update")
        return job
    
    def schedule_interval_update(self, interval: int, unit: str, update_func: Callable):
        """
        Schedule update at interval
        
        Args:
            interval: Interval number
            unit: Unit of time ('seconds', 'minutes', 'hours', 'days')
            update_func: Function to call for update
        """
        if unit == 'seconds':
            job = self.scheduler.every(interval).seconds.do(
                self._execute_update,
                update_func,
                f'every_{interval}_seconds'
            )
        elif unit == 'minutes':
            job = self.scheduler.every(interval).minutes.do(
                self._execute_update,
                update_func,
                f'every_{interval}_minutes'
            )
        elif unit == 'hours':
            job = self.scheduler.every(interval).hours.do(
                self._execute_update,
                update_func,
                f'every_{interval}_hours'
            )
        elif unit == 'days':
            job = self.scheduler.every(interval).days.do(
                self._execute_update,
                update_func,
                f'every_{interval}_days'
            )
        
        print(f"✅ Scheduled update every {interval} {unit}")
        return job
    
    def _execute_update(self, update_func: Callable, update_type: str):
        """
        Execute update function
        
        Args:
            update_func: Function to execute
            update_type: Type of update for logging
        """
        print(f"\n🔄 Executing {update_type} update...")
        
        try:
            start_time = time.time()
            
            # Execute update function
            result = update_func()
            
            duration = time.time() - start_time
            
            # Log update
            self._log_update(update_type, 'success', result, duration)
            
            print(f"✅ Update completed in {duration:.2f} seconds")
            
        except Exception as e:
            print(f"❌ Update failed: {str(e)}")
            self._log_update(update_type, 'failed', str(e), 0)
    
    def _log_update(self, update_type: str, status: str, data: any, duration: float):
        """
        Log update to history
        
        Args:
            update_type: Type of update
            status: Status (success/failed)
            data: Update data or error message
            duration: Execution time in seconds
        """
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'update_type': update_type,
            'status': status,
            'data': data,
            'duration': duration
        }
        
        self.update_log.append(log_entry)
    
    def start(self):
        """Start the scheduler in background thread"""
        if self.is_running:
            print("⚠️ Scheduler is already running")
            return
        
        self.is_running = True
        self.scheduler_thread = threading.Thread(target=self._run_scheduler, daemon=True)
        self.scheduler_thread.start()
        
        print("🚀 Scheduler started in background")
    
    def _run_scheduler(self):
        """Run scheduler loop (internal)"""
        print("⏰ Scheduler loop running...")
        
        while self.is_running:
            self.scheduler.run_pending()
            time.sleep(1)
    
    def stop(self):
        """Stop the scheduler"""
        self.is_running = False
        
        if self.scheduler_thread:
            self.scheduler_thread.join(timeout=5)
        
        print("⏹️ Scheduler stopped")
    
    def get_scheduled_jobs(self) -> List[Dict]:
        """
        Get list of scheduled jobs
        
        Returns:
            List of job information
        """
        jobs = []
        
        for job in self.scheduler.jobs:
            job_info = {
                'name': job.name,
                'next_run': str(job.next_run),
                'interval': job.interval,
                'unit': job.unit
            }
            jobs.append(job_info)
        
        return jobs
    
    def clear_all_jobs(self):
        """Clear all scheduled jobs"""
        self.scheduler.clear()
        print("✅ All scheduled jobs cleared")
    
    def get_update_log(self, limit: int = 10) -> List[Dict]:
        """
        Get recent update logs
        
        Args:
            limit: Number of logs to return
            
        Returns:
            List of update logs
        """
        return self.update_log[-limit:]
    
    def export_log(self, filepath: str):
        """
        Export update log to file
        
        Args:
            filepath: Path to export file
        """
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        with open(filepath, 'w') as f:
            json.dump(self.update_log, f, indent=2)
        
        print(f"✅ Update log exported to {filepath}")


# Example update functions
def fetch_new_medical_content() -> Dict:
    """Example: Fetch new medical content from external source"""
    print("📥 Fetching new medical content...")
    
    # Simulate fetching data
    new_qa = [
        {
            'question': 'What is a new medical condition?',
            'answer': 'This is a new medical condition discovered recently...',
            'source': 'external_api',
            'tags': ['new', 'recent'],
            'confidence': 0.85
        }
    ]
    
    return {
        'status': 'success',
        'items_fetched': len(new_qa),
        'source': 'external_medical_api'
    }


def validate_knowledge_base() -> Dict:
    """Example: Validate knowledge base quality"""
    print("✓ Validating knowledge base...")
    
    # Simulate validation
    validation_report = {
        'total_qa_pairs': 100,
        'invalid_pairs': 2,
        'confidence_issues': 3,
        'duplicates_found': 1
    }
    
    return {
        'status': 'success',
        'validation_report': validation_report
    }


def sync_external_sources() -> Dict:
    """Example: Sync with external medical databases"""
    print("🔄 Syncing with external sources...")
    
    # Simulate sync
    sync_report = {
        'sources_synced': 5,
        'new_items': 50,
        'updated_items': 10,
        'removed_items': 2
    }
    
    return {
        'status': 'success',
        'sync_report': sync_report
    }


# Example usage
if __name__ == "__main__":
    print("⏰ Update Scheduler Example\n")
    print("="*70)
    
    # Mock knowledge base manager
    class MockKBManager:
        pass
    
    # Initialize scheduler
    scheduler = UpdateScheduler(MockKBManager())
    
    # Schedule updates
    print("\n📅 Scheduling update tasks...")
    
    scheduler.schedule_interval_update(5, 'seconds', fetch_new_medical_content)
    scheduler.schedule_interval_update(10, 'seconds', validate_knowledge_base)
    scheduler.schedule_interval_update(15, 'seconds', sync_external_sources)
    
    # Get scheduled jobs
    print("\n📋 Scheduled Jobs:")
    for job in scheduler.get_scheduled_jobs():
        print(f"  - {job}")
    
    # Start scheduler
    print("\n🚀 Starting scheduler (for 30 seconds)...")
    scheduler.start()
    
    try:
        # Run for 30 seconds
        time.sleep(30)
    except KeyboardInterrupt:
        pass
    finally:
        scheduler.stop()
    
    # Show logs
    print("\n📊 Update Logs:")
    for log in scheduler.get_update_log(limit=5):
        print(f"\n  Timestamp: {log['timestamp']}")
        print(f"  Type: {log['update_type']}")
        print(f"  Status: {log['status']}")
        print(f"  Duration: {log['duration']:.2f}s")
    
    print("\n" + "="*70)
