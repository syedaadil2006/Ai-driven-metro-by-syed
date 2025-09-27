from typing import Dict, List
from datetime import datetime
from models import Trainset, Department

class ConstraintManager:
    def __init__(self):
        self.constraints = self._load_default_constraints()
    
    def _load_default_constraints(self) -> Dict:
        return {
            'min_trainsets_required': 18,
            'max_maintenance_capacity': 7,
            'cleaning_slots_per_night': 4,
            'max_shunting_operations': 10,
            'min_fitness_validity_days': 2,
            'max_mileage_deviation_percent': 20,
            'maintenance_interval_days': 30,
            'cleaning_interval_days': 7,
            'required_departments': [dept for dept in Department]
        }
    
    def validate_trainset_fitness(self, trainset: Trainset) -> bool:
        """Validate if trainset meets all fitness requirements"""
        if not trainset.has_valid_fitness_certificates():
            return False
        
        # Check if any critical job cards are open
        if trainset.get_critical_job_cards():
            return False
        
        # Check maintenance interval
        if trainset.days_since_maintenance() > self.constraints['maintenance_interval_days']:
            return False
        
        return True
    
    def check_maintenance_capacity(self, maintenance_count: int) -> bool:
        return maintenance_count <= self.constraints['max_maintenance_capacity']
    
    def check_service_requirement(self, induction_count: int) -> bool:
        return induction_count >= self.constraints['min_trainsets_required']
    
    def evaluate_stabling_efficiency(self, trainset: Trainset, target_position: str) -> float:
        """Evaluate shunting efficiency for stabling position changes"""
        position_scores = {
            'IBL': 1.0,    # Inspection Bay Line - optimal
            'MAIN': 0.7,   # Main stabling line
            'REMOTE': 0.4, # Remote stabling
            'DEPOT': 0.6   # Depot line
        }
        
        current_score = position_scores.get(
            trainset.stabling_position.split('_')[0], 0.5
        )
        target_score = position_scores.get(target_position.split('_')[0], 0.5)
        
        return target_score - current_score  # Positive if improvement
    
    def get_violations(self, trainsets: List[Trainset], induction_list: List[str]) -> List[str]:
        """Get all constraint violations for a solution"""
        violations = []
        
        # Service requirement check
        if len(induction_list) < self.constraints['min_trainsets_required']:
            violations.append(
                f"Insufficient trainsets: {len(induction_list)} < {self.constraints['min_trainsets_required']}"
            )
        
        # Maintenance capacity check
        maintenance_count = len([
            ts for ts in trainsets 
            if ts.trainset_id not in induction_list and self._needs_immediate_maintenance(ts)
        ])
        
        if maintenance_count > self.constraints['max_maintenance_capacity']:
            violations.append(
                f"Maintenance capacity exceeded: {maintenance_count} > {self.constraints['max_maintenance_capacity']}"
            )
        
        # Fitness validation for induction trainsets
        for trainset_id in induction_list:
            trainset = next((ts for ts in trainsets if ts.trainset_id == trainset_id), None)
            if trainset and not self.validate_trainset_fitness(trainset):
                violations.append(f"Trainset {trainset_id} has fitness issues")
        
        return violations
    
    def _needs_immediate_maintenance(self, trainset: Trainset) -> bool:
        """Check if trainset needs immediate maintenance"""
        return (len(trainset.get_critical_job_cards()) > 0 or 
                trainset.days_since_maintenance() > self.constraints['maintenance_interval_days'] * 1.2)