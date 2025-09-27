from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from typing import List, Dict, Optional

class Department(Enum):
    ROLLING_STOCK = "rolling_stock"
    SIGNALLING = "signalling"
    TELECOM = "telecom"

class MaintenancePriority(Enum):
    CRITICAL = 3
    HIGH = 2
    MEDIUM = 1
    LOW = 0

class OperationalStatus(Enum):
    ACTIVE = "active"
    MAINTENANCE = "maintenance"
    STANDBY = "standby"
    OUT_OF_SERVICE = "out_of_service"

@dataclass
class FitnessCertificate:
    department: Department
    valid_from: datetime
    valid_until: datetime
    certificate_id: str
    
    def is_valid(self) -> bool:
        return datetime.now() <= self.valid_until
    
    def days_until_expiry(self) -> int:
        return (self.valid_until - datetime.now()).days

@dataclass
class JobCard:
    card_id: str
    trainset_id: str
    description: str
    priority: MaintenancePriority
    estimated_hours: float
    status: str  # 'open', 'in_progress', 'closed'
    created_date: datetime
    due_date: datetime
    department: Department
    
    def is_overdue(self) -> bool:
        return datetime.now() > self.due_date and self.status != 'closed'
    
    def is_critical(self) -> bool:
        return self.priority == MaintenancePriority.CRITICAL

@dataclass
class BrandingContract:
    contract_id: str
    advertiser: str
    trainset_id: str
    exposure_hours_required: int
    exposure_hours_achieved: int
    sla_penalty_rate: float
    valid_until: datetime
    monthly_target: int
    
    def completion_ratio(self) -> float:
        return self.exposure_hours_achieved / self.exposure_hours_required
    
    def is_active(self) -> bool:
        return datetime.now() <= self.valid_until

@dataclass
class MaintenanceHistory:
    date: datetime
    description: str
    duration_hours: float
    cost: float
    department: Department

@dataclass
class Trainset:
    trainset_id: str
    mileage: float
    last_maintenance: datetime
    fitness_certificates: List[FitnessCertificate] = field(default_factory=list)
    job_cards: List[JobCard] = field(default_factory=list)
    branding_contracts: List[BrandingContract] = field(default_factory=list)
    maintenance_history: List[MaintenanceHistory] = field(default_factory=list)
    stabling_position: str = "UNKNOWN"
    last_cleaning: datetime = field(default_factory=datetime.now)
    operational_status: OperationalStatus = OperationalStatus.ACTIVE
    model_type: str = "Standard"
    commissioning_date: datetime = field(default_factory=datetime.now)
    
    def get_open_job_cards(self) -> List[JobCard]:
        return [jc for jc in self.job_cards if jc.status != 'closed']
    
    def get_critical_job_cards(self) -> List[JobCard]:
        return [jc for jc in self.get_open_job_cards() if jc.is_critical()]
    
    def has_valid_fitness_certificates(self) -> bool:
        return all(cert.is_valid() for cert in self.fitness_certificates)
    
    def days_since_maintenance(self) -> int:
        return (datetime.now() - self.last_maintenance).days
    
    def days_since_cleaning(self) -> int:
        return (datetime.now() - self.last_cleaning).days

@dataclass
class OptimizationResult:
    timestamp: datetime
    induction_list: List[Dict]
    standby_list: List[str]
    maintenance_list: List[str]
    optimization_status: str
    total_score: float
    constraints_violated: List[str]
    execution_time: float
    
    def to_dict(self) -> Dict:
        return {
            'timestamp': self.timestamp.isoformat(),
            'induction_list': self.induction_list,
            'standby_list': self.standby_list,
            'maintenance_list': self.maintenance_list,
            'optimization_status': self.optimization_status,
            'total_score': self.total_score,
            'constraints_violated': self.constraints_violated,
            'execution_time': self.execution_time
        }

@dataclass
class ScenarioConfig:
    name: str
    changes: Dict
    weights: Dict
    constraints: Dict