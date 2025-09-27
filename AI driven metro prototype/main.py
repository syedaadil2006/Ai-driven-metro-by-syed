import logging
import json
from datetime import datetime, timedelta
from typing import List
import random

from models import Trainset, FitnessCertificate, Department, OperationalStatus
from constraints import ConstraintManager
from scoring import ScoreCalculator
from optimizer import TrainInductionOptimizer
from data_integration import create_default_integrator
from ml_predictor import MLPredictor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class KMRLTrainScheduler:
    def __init__(self):
        self.constraint_manager = ConstraintManager()
        self.score_calculator = ScoreCalculator()
        self.optimizer = TrainInductionOptimizer(self.constraint_manager, self.score_calculator)
        self.data_integrator = create_default_integrator()
        self.ml_predictor = MLPredictor()
        self.trainsets = []
    
    def load_sample_data(self, num_trainsets: int = 25) -> List[Trainset]:
        """Create sample data for demonstration"""
        logger.info(f"Creating sample data for {num_trainsets} trainsets")
        
        trainsets = []
        departments = list(Department)
        
        for i in range(1, num_trainsets + 1):
            trainset_id = f"TS{i:03d}"
            
            # Create fitness certificates for all departments
            fitness_certs = []
            for dept in departments:
                validity_days = random.randint(5, 30)
                fitness_certs.append(
                    FitnessCertificate(
                        department=dept,
                        valid_from=datetime.now() - timedelta(days=10),
                        valid_until=datetime.now() + timedelta(days=validity_days),
                        certificate_id=f"{dept.value}_{trainset_id}_{datetime.now().strftime('%Y%m%d')}"
                    )
                )
            
            # Create trainset with varying characteristics
            trainset = Trainset(
                trainset_id=trainset_id,
                mileage=120000 + (i * 2000) + random.randint(-1000, 1000),
                last_maintenance=datetime.now() - timedelta(days=random.randint(5, 35)),
                fitness_certificates=fitness_certs,
                stabling_position=random.choice(['IBL', 'MAIN_1', 'MAIN_2', 'DEPOT_1', 'DEPOT_2', 'REMOTE']),
                last_cleaning=datetime.now() - timedelta(days=random.randint(1, 10)),
                operational_status=OperationalStatus.ACTIVE,
                model_type=random.choice(['Standard', 'Premium']),
                commissioning_date=datetime.now() - timedelta(days=random.randint(100, 1000))
            )
            
            trainsets.append(trainset)
        
        self.trainsets = trainsets
        logger.info(f"Sample data created for {len(trainsets)} trainsets")
        return trainsets
    
    def integrate_real_data(self, data_config: dict):
        """Integrate real data from various sources"""
        logger.info("Integrating real data from configured sources")
        self.trainsets = self.data_integrator.integrate_data(self.trainsets, data_config)
    
    def generate_schedule(self) -> dict:
        """Generate the optimal induction schedule"""
        logger.info("Generating optimal induction schedule")
        
        if not self.trainsets:
            logger.error("No trainset data available")
            return {}
        
        result = self.optimizer.optimize(self.trainsets)
        
        # Format results for display
        return self._format_results(result)
    
    def _format_results(self, result) -> dict:
        """Format results for display"""
        output = {
            'summary': {
                'generated_at': result.timestamp.isoformat(),
                'optimization_status': result.optimization_status,
                'total_score': round(result.total_score, 3),
                'execution_time_seconds': round(result.execution_time, 2),
                'trainsets_inducted': len(result.induction_list),
                'trainsets_standby': len(result.standby_list),
                'trainsets_maintenance': len(result.maintenance_list)
            },
            'induction_list': result.induction_list,
            'constraint_violations': result.constraints_violated,
            'details': {
                'service_readiness': f"{len(result.induction_list)}/{self.constraint_manager.constraints['min_trainsets_required']} required",
                'maintenance_utilization': f"{len(result.maintenance_list)}/{self.constraint_manager.constraints['max_maintenance_capacity']} capacity"
            }
        }
        
        return output
    
    def display_results(self, results: dict):
        """Display results in a formatted way"""
        print("\n" + "="*80)
        print("KOCHI METRO RAIL LIMITED - AI-DRIVEN TRAIN INDUCTION SCHEDULE")
        print("="*80)
        
        summary = results['summary']
        print(f"\nGENERATED: {summary['generated_at']}")
        print(f"STATUS: {summary['optimization_status']}")
        print(f"SCORE: {summary['total_score']}")
        print(f"EXECUTION TIME: {summary['execution_time_seconds']} seconds")
        
        print(f"\nFLEET DISTRIBUTION:")
        print(f"  • Induction: {summary['trainsets_inducted']} trainsets")
        print(f"  • Standby: {summary['trainsets_standby']} trainsets") 
        print(f"  • Maintenance: {summary['trainsets_maintenance']} trainsets")
        
        print(f"\nOPERATIONAL READINESS:")
        print(f"  • Service: {results['details']['service_readiness']}")
        print(f"  • Maintenance: {results['details']['maintenance_utilization']}")
        
        if results['constraint_violations']:
            print(f"\n⚠️  CONSTRAINT VIOLATIONS:")
            for violation in results['constraint_violations']:
                print(f"   • {violation}")
        else:
            print(f"\n✅ All constraints satisfied")
        
        print(f"\nTOP 10 TRAINSETS FOR INDUCTION:")
        print("-" * 60)
        for i, train in enumerate(results['induction_list'][:10], 1):
            print(f"{i:2d}. {train['trainset_id']} (Score: {train['score']:.3f})")
            if train['reasons']:
                print(f"     Reasons: {', '.join(train['reasons'][:2])}")

def main():
    """Main execution function"""
    try:
        # Initialize scheduler
        scheduler = KMRLTrainScheduler()
        
        # Load sample data (in real implementation, this would be real data)
        scheduler.load_sample_data(25)
        
        # Generate optimal schedule
        results = scheduler.generate_schedule()
        
        # Display results
        scheduler.display_results(results)
        
        # Save results to file
        with open('induction_schedule.json', 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        logger.info("Induction schedule saved to induction_schedule.json")
        
    except Exception as e:
        logger.error(f"Error in main execution: {e}")
        raise

if __name__ == "__main__":
    main()