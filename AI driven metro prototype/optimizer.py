import pulp
import time
import copy
import logging
from typing import List, Dict
from datetime import datetime
from models import Trainset, OptimizationResult
from constraints import ConstraintManager
from scoring import ScoreCalculator

logger = logging.getLogger(__name__)

class TrainInductionOptimizer:
    def __init__(self, constraint_manager: ConstraintManager, score_calculator: ScoreCalculator):
        self.constraint_manager = constraint_manager
        self.score_calculator = score_calculator
        self.solver = pulp.PULP_CBC_CMD(msg=0)  # Quiet mode
    
    def optimize(self, trainsets: List[Trainset]) -> OptimizationResult:
        """Main optimization function using linear programming"""
        start_time = time.time()
        
        # Calculate scores for all trainsets
        scores = self.score_calculator.calculate_trainset_scores(trainsets)
        
        # Create optimization problem
        prob = pulp.LpProblem("KMRL_Train_Induction_Optimization", pulp.LpMaximize)
        
        # Decision variables: 1 if trainset is inducted, 0 otherwise
        induction_vars = {}
        for trainset in trainsets:
            induction_vars[trainset.trainset_id] = pulp.LpVariable(
                f"induct_{trainset.trainset_id}", 0, 1, pulp.LpInteger
            )
        
        # Objective function: Maximize total score
        prob += pulp.lpSum([
            scores[ts.trainset_id]['overall'] * induction_vars[ts.trainset_id] 
            for ts in trainsets
        ]), "Total_Optimization_Score"
        
        # Add constraints
        self._add_constraints(prob, trainsets, induction_vars)
        
        # Solve the problem
        prob.solve(self.solver)
        
        # Extract results
        result = self._extract_results(prob, trainsets, induction_vars, scores, start_time)
        
        return result
    
    def _add_constraints(self, prob, trainsets, induction_vars):
        """Add all constraints to the optimization problem"""
        
        # Minimum trainsets required for service
        prob += pulp.lpSum([induction_vars[ts.trainset_id] for ts in trainsets]) >= \
                self.constraint_manager.constraints['min_trainsets_required'], \
                "Min_Service_Requirement"
        
        # Fitness certificate constraints
        for trainset in trainsets:
            if not self.constraint_manager.validate_trainset_fitness(trainset):
                prob += induction_vars[trainset.trainset_id] == 0, \
                        f"Invalid_Fitness_{trainset.trainset_id}"
        
        # Maintenance capacity constraint 
        # This ensures we don't induct trainsets that need immediate maintenance
        critical_maintenance_needed = [
            induction_vars[ts.trainset_id] for ts in trainsets 
            if self.constraint_manager._needs_immediate_maintenance(ts)
        ]
        
        if critical_maintenance_needed:
            prob += pulp.lpSum(critical_maintenance_needed) <= \
                    len(critical_maintenance_needed) - \
                    self.constraint_manager.constraints['max_maintenance_capacity'], \
                    "Maintenance_Capacity_Constraint"
    
    def _extract_results(self, prob, trainsets, induction_vars, scores, start_time):
        """Extract and format optimization results"""
        
        induction_list = []
        standby_list = []
        maintenance_list = []
        
        for trainset in trainsets:
            var_value = pulp.value(induction_vars[trainset.trainset_id])
            
            if var_value == 1:
                induction_list.append({
                    'trainset_id': trainset.trainset_id,
                    'score': scores[trainset.trainset_id]['overall'],
                    'reliability_score': scores[trainset.trainset_id]['reliability'],
                    'maintenance_score': scores[trainset.trainset_id]['maintenance'],
                    'branding_score': scores[trainset.trainset_id]['branding'],
                    'efficiency_score': scores[trainset.trainset_id]['efficiency'],
                    'reasons': scores[trainset.trainset_id]['reasons'][:3]  # Top 3 reasons
                })
            else:
                if self.constraint_manager._needs_immediate_maintenance(trainset):
                    maintenance_list.append(trainset.trainset_id)
                else:
                    standby_list.append(trainset.trainset_id)
        
        # Sort induction list by score
        induction_list.sort(key=lambda x: x['score'], reverse=True)
        
        execution_time = time.time() - start_time
        
        result = OptimizationResult(
            timestamp=datetime.now(),
            induction_list=induction_list,
            standby_list=standby_list,
            maintenance_list=maintenance_list,
            optimization_status=pulp.LpStatus[prob.status],
            total_score=pulp.value(prob.objective) if prob.objective else 0.0,
            constraints_violated=self.constraint_manager.get_violations(trainsets, 
                                                                       [item['trainset_id'] for item in induction_list]),
            execution_time=execution_time
        )
        
        return result
    
    def generate_what_if_analysis(self, trainsets: List[Trainset], 
                                scenario_changes: Dict) -> OptimizationResult:
        """Generate what-if analysis for different scenarios"""
        original_trainsets = self._deep_copy_trainsets(trainsets)
        
        try:
            # Apply scenario changes to trainsets
            modified_trainsets = self._apply_scenario_changes(trainsets, scenario_changes)
            
            # Re-run optimization with modified data
            result = self.optimize(modified_trainsets)
            return result
            
        finally:
            # Restore original trainset data
            trainsets.clear()
            trainsets.extend(original_trainsets)
    
    def _apply_scenario_changes(self, trainsets: List[Trainset], changes: Dict) -> List[Trainset]:
        """Apply scenario changes to trainsets"""
        for change in changes.get('changes', []):
            trainset = next((ts for ts in trainsets if ts.trainset_id == change['trainset_id']), None)
            if trainset:
                if 'mileage' in change:
                    trainset.mileage = change['mileage']
                if 'stabling_position' in change:
                    trainset.stabling_position = change['stabling_position']
                # Add more attribute changes as needed
        return trainsets
    
    def _deep_copy_trainsets(self, trainsets: List[Trainset]) -> List[Trainset]:
        """Create a proper deep copy of trainsets for scenario analysis"""
        try:
            return copy.deepcopy(trainsets)
        except Exception as e:
            logger.warning(f"Deep copy failed, using manual cloning: {e}")
            return self._manual_clone_trainsets(trainsets)
    
    def _manual_clone_trainsets(self, trainsets: List[Trainset]) -> List[Trainset]:
        """Manual cloning as fallback when deepcopy fails"""
        cloned_trainsets = []
        for trainset in trainsets:
            # Create new Trainset instance with copied basic attributes
            cloned_trainset = Trainset(
                trainset_id=trainset.trainset_id,
                mileage=trainset.mileage,
                last_maintenance=trainset.last_maintenance,
                stabling_position=trainset.stabling_position,
                last_cleaning=trainset.last_cleaning,
                operational_status=trainset.operational_status,
                model_type=trainset.model_type,
                commissioning_date=trainset.commissioning_date
            )
            
            # Manually copy lists of complex objects
            cloned_trainset.fitness_certificates = copy.deepcopy(trainset.fitness_certificates)
            cloned_trainset.job_cards = copy.deepcopy(trainset.job_cards)
            cloned_trainset.branding_contracts = copy.deepcopy(trainset.branding_contracts)
            cloned_trainset.maintenance_history = copy.deepcopy(trainset.maintenance_history)
            
            cloned_trainsets.append(cloned_trainset)
        
        return cloned_trainsets