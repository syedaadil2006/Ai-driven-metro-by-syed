import pandas as pd
import json
from datetime import datetime
from typing import List, Dict, Any
import logging
from models import Trainset, FitnessCertificate, JobCard, BrandingContract, Department, MaintenancePriority

logger = logging.getLogger(__name__)

class DataIntegrator:
    def __init__(self):
        self.data_sources = {}
    
    def register_data_source(self, name: str, handler):
        """Register a data source handler"""
        self.data_sources[name] = handler
    
    def integrate_data(self, trainsets: List[Trainset], source_configs: Dict) -> List[Trainset]:
        """Integrate data from all registered sources"""
        logger.info("Starting data integration from multiple sources...")
        
        for source_name, config in source_configs.items():
            if source_name in self.data_sources:
                try:
                    trainsets = self.data_sources[source_name](trainsets, config)
                    logger.info(f"Successfully integrated data from {source_name}")
                except Exception as e:
                    logger.error(f"Error integrating data from {source_name}: {e}")
            else:
                logger.warning(f"Unknown data source: {source_name}")
        
        return trainsets

class MaximoDataHandler:
    """Handler for IBM Maximo job card data"""
    
    @staticmethod
    def process(trainsets: List[Trainset], config: Dict) -> List[Trainset]:
        """Process Maximo job card data"""
        maximo_data = config.get('data', [])
        
        for record in maximo_data:
            trainset = next((ts for ts in trainsets if ts.trainset_id == record['trainset_id']), None)
            if trainset:
                job_card = JobCard(
                    card_id=record['card_id'],
                    trainset_id=record['trainset_id'],
                    description=record['description'],
                    priority=MaintenancePriority[record['priority'].upper()],
                    estimated_hours=record['estimated_hours'],
                    status=record['status'],
                    created_date=datetime.fromisoformat(record['created_date'].replace('Z', '+00:00')),
                    due_date=datetime.fromisoformat(record['due_date'].replace('Z', '+00:00')),
                    department=Department[record['department'].upper()]
                )
                trainset.job_cards.append(job_card)
        
        return trainsets

class IoTDataHandler:
    """Handler for IoT sensor data"""
    
    @staticmethod
    def process(trainsets: List[Trainset], config: Dict) -> List[Trainset]:
        """Process IoT sensor data"""
        iot_data = config.get('data', [])
        
        for sensor_readings in iot_data:
            trainset = next((ts for ts in trainsets if ts.trainset_id == sensor_readings['trainset_id']), None)
            if trainset:
                # Update trainset with IoT data
                trainset.mileage = sensor_readings.get('mileage', trainset.mileage)
                # Add more IoT parameter updates as needed
        
        return trainsets

class ManualOverrideHandler:
    """Handler for manual overrides from supervisors"""
    
    @staticmethod
    def process(trainsets: List[Trainset], config: Dict) -> List[Trainset]:
        """Process manual overrides"""
        overrides = config.get('data', [])
        
        for override in overrides:
            trainset = next((ts for ts in trainsets if ts.trainset_id == override['trainset_id']), None)
            if trainset and override.get('force_induction'):
                # Implement override logic
                pass
        
        return trainsets

class BrandingDataHandler:
    """Handler for branding contract data"""
    
    @staticmethod
    def process(trainsets: List[Trainset], config: Dict) -> List[Trainset]:
        """Process branding contract data"""
        branding_data = config.get('data', [])
        
        for contract_data in branding_data:
            trainset = next((ts for ts in trainsets if ts.trainset_id == contract_data['trainset_id']), None)
            if trainset:
                contract = BrandingContract(
                    contract_id=contract_data['contract_id'],
                    advertiser=contract_data['advertiser'],
                    trainset_id=contract_data['trainset_id'],
                    exposure_hours_required=contract_data['exposure_hours_required'],
                    exposure_hours_achieved=contract_data['exposure_hours_achieved'],
                    sla_penalty_rate=contract_data['sla_penalty_rate'],
                    valid_until=datetime.fromisoformat(contract_data['valid_until'].replace('Z', '+00:00')),
                    monthly_target=contract_data.get('monthly_target', 0)
                )
                trainset.branding_contracts.append(contract)
        
        return trainsets

# Create default data integrator with all handlers
def create_default_integrator():
    integrator = DataIntegrator()
    integrator.register_data_source('maximo', MaximoDataHandler.process)
    integrator.register_data_source('iot', IoTDataHandler.process)
    integrator.register_data_source('manual', ManualOverrideHandler.process)
    integrator.register_data_source('branding', BrandingDataHandler.process)
    return integrator