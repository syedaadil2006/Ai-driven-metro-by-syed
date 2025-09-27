from typing import Dict, List, Tuple
import numpy as np
from datetime import datetime
from models import Trainset, MaintenancePriority

class ScoreCalculator:
    def __init__(self, weights: Dict[str, float] = None):
        self.weights = weights or {
            'reliability': 0.35,
            'maintenance_cost': 0.25,
            'branding_sla': 0.20,
            'operational_efficiency': 0.20
        }
        
        # Normalize weights to sum to 1
        total = sum(self.weights.values())
        self.weights = {k: v/total for k, v in self.weights.items()}
    
    def calculate_trainset_scores(self, trainsets: List[Trainset]) -> Dict[str, Dict]:
        """Calculate multi-dimensional scores for all trainsets"""
        scores = {}
        
        for trainset in trainsets:
            reliability_score, reliability_reasons = self._calculate_reliability_score(trainset)
            maintenance_score, maintenance_reasons = self._calculate_maintenance_score(trainset, trainsets)
            branding_score, branding_reasons = self._calculate_branding_score(trainset)
            efficiency_score, efficiency_reasons = self._calculate_efficiency_score(trainset)
            
            overall_score = (
                reliability_score * self.weights['reliability'] +
                maintenance_score * self.weights['maintenance_cost'] +
                branding_score * self.weights['branding_sla'] +
                efficiency_score * self.weights['operational_efficiency']
            )
            
            scores[trainset.trainset_id] = {
                'overall': overall_score,
                'reliability': reliability_score,
                'maintenance': maintenance_score,
                'branding': branding_score,
                'efficiency': efficiency_score,
                'reasons': reliability_reasons + maintenance_reasons + branding_reasons + efficiency_reasons,
                'details': {
                    'reliability_details': reliability_reasons,
                    'maintenance_details': maintenance_reasons,
                    'branding_details': branding_reasons,
                    'efficiency_details': efficiency_reasons
                }
            }
        
        return scores
    
    def _calculate_reliability_score(self, trainset: Trainset) -> Tuple[float, List[str]]:
        """Calculate reliability score with detailed reasons"""
        score = 1.0
        reasons = []
        
        # Fitness certificates check
        for cert in trainset.fitness_certificates:
            days_remaining = cert.days_until_expiry()
            if days_remaining < 0:
                score = 0.0
                reasons.append(f"{cert.department.value} certificate expired")
            elif days_remaining < 2:
                score *= 0.7
                reasons.append(f"{cert.department.value} certificate expiring in {days_remaining} days")
        
        # Critical job cards check
        critical_jobs = trainset.get_critical_job_cards()
        if critical_jobs:
            score *= 0.5
            reasons.append(f"{len(critical_jobs)} critical job cards open")
        
        # Maintenance overdue check
        if trainset.days_since_maintenance() > 45:  # 50% beyond normal interval
            score *= 0.8
            reasons.append("Maintenance significantly overdue")
        
        return max(0.0, score), reasons
    
    def _calculate_maintenance_score(self, trainset: Trainset, all_trainsets: List[Trainset]) -> Tuple[float, List[str]]:
        """Calculate maintenance optimization score"""
        reasons = []
        
        # Mileage balancing
        avg_mileage = np.mean([ts.mileage for ts in all_trainsets])
        mileage_deviation = (trainset.mileage - avg_mileage) / avg_mileage
        
        # Positive score for trainsets that need mileage reduction
        mileage_score = max(0.0, min(1.0, mileage_deviation))
        if mileage_deviation > 0.1:
            reasons.append(f"High mileage ({mileage_deviation:.1%} above average)")
        
        # Maintenance urgency
        days_since_maint = trainset.days_since_maintenance()
        maintenance_urgency = min(1.0, days_since_maint / 30)
        if days_since_maint > 25:
            reasons.append("Approaching maintenance interval")
        
        combined_score = (mileage_score + maintenance_urgency) / 2
        return combined_score, reasons
    
    def _calculate_branding_score(self, trainset: Trainset) -> Tuple[float, List[str]]:
        """Calculate branding SLA compliance score"""
        if not trainset.branding_contracts:
            return 0.5, ["No branding contracts"]
        
        total_score = 0
        reasons = []
        active_contracts = [c for c in trainset.branding_contracts if c.is_active()]
        
        if not active_contracts:
            return 0.3, ["No active branding contracts"]
        
        for contract in active_contracts:
            completion_ratio = contract.completion_ratio()
            days_remaining = (contract.valid_until - datetime.now()).days
            
            # Urgency factor: higher for contracts nearing expiry with low completion
            urgency = max(0.0, 1 - (completion_ratio * days_remaining / 30))
            total_score += urgency
            
            if completion_ratio < 0.8 and days_remaining < 15:
                reasons.append(f"Low branding exposure for {contract.advertiser}")
        
        final_score = min(1.0, total_score / len(active_contracts))
        return final_score, reasons
    
    def _calculate_efficiency_score(self, trainset: Trainset) -> Tuple[float, List[str]]:
        """Calculate operational efficiency score"""
        reasons = []
        
        # Stabling position optimization
        position_score = self._evaluate_stabling_position(trainset.stabling_position)
        if position_score < 0.6:
            reasons.append("Suboptimal stabling position")
        
        # Cleaning schedule optimization
        days_since_cleaning = trainset.days_since_cleaning()
        cleaning_score = min(1.0, days_since_cleaning / 7)
        if days_since_cleaning > 5:
            reasons.append("Needs cleaning")
        
        combined_score = (position_score + cleaning_score) / 2
        return combined_score, reasons
    
    def _evaluate_stabling_position(self, position: str) -> float:
        """Evaluate stabling position for operational efficiency"""
        position_efficiency = {
            'IBL': 0.9,    # Inspection Bay Line - optimal for maintenance
            'MAIN_1': 0.8, # Primary main line
            'MAIN_2': 0.7, # Secondary main line  
            'DEPOT_1': 0.6, # Depot line 1
            'DEPOT_2': 0.5, # Depot line 2
            'REMOTE': 0.3  # Remote stabling
        }
        return position_efficiency.get(position, 0.5)