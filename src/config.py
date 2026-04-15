"""
Configuration manager for RAG system
Handles loading and managing configurations and prompts
"""

import yaml
import json
from pathlib import Path
from typing import Dict, Any, Optional
from pydantic_settings import BaseSettings
from loguru import logger
import importlib.util

class ConfigManager:
    """Manages configuration and prompt loading"""
    
    def __init__(self, config_path: str = "config/base_config.yaml"):
        self.config_path = Path(config_path)
        self.config: Dict[str, Any] = {}
        self.prompts: Dict[str, str] = {}
        self._load_config()
        self._load_prompts()
    
    def _load_config(self) -> None:
        """Load YAML configuration file"""
        if not self.config_path.exists():
            logger.warning(f"Config file not found at {self.config_path}")
            return
        
        try:
            with open(self.config_path, 'r') as f:
                self.config = yaml.safe_load(f)
            logger.info(f"Loaded configuration from {self.config_path}")
        except Exception as e:
            logger.error(f"Failed to load config: {e}")
            raise
    
    def _load_prompts(self) -> None:
        """Load versioned prompt templates"""
        config_dir = Path("config")
        
        # Find the latest prompt version file
        prompt_files = sorted(config_dir.glob("prompts_v*.py"))
        if not prompt_files:
            logger.warning("No prompt files found")
            return
        
        latest_prompt_file = prompt_files[-1]
        spec = importlib.util.spec_from_file_location("prompts_module", latest_prompt_file)
        prompts_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(prompts_module)
        
        self.prompts = prompts_module.PROMPTS
        self.prompt_version = getattr(prompts_module, 'PROMPT_VERSION', 'unknown')
        logger.info(f"Loaded prompts version {self.prompt_version}")
    
    def get_config(self, key: str, default: Any = None) -> Any:
        """Get configuration value by dot-notation key"""
        keys = key.split('.')
        value = self.config
        
        try:
            for k in keys:
                value = value[k]
            return value
        except (KeyError, TypeError):
            return default
    
    def get_prompt(self, prompt_name: str) -> Optional[str]:
        """Get prompt template by name"""
        return self.prompts.get(prompt_name)
    
    def get_all_config(self) -> Dict[str, Any]:
        """Get entire configuration dictionary"""
        return self.config
    
    def get_all_prompts(self) -> Dict[str, str]:
        """Get all prompts"""
        return self.prompts
    
    def update_config(self, key: str, value: Any) -> None:
        """Update configuration value in memory"""
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
        logger.info(f"Updated config: {key} = {value}")
    
    def save_config(self, output_path: Optional[str] = None) -> None:
        """Save current configuration to YAML file"""
        path = Path(output_path or self.config_path)
        
        try:
            with open(path, 'w') as f:
                yaml.dump(self.config, f, default_flow_style=False)
            logger.info(f"Saved configuration to {path}")
        except Exception as e:
            logger.error(f"Failed to save config: {e}")
            raise


class Settings(BaseSettings):
    """Pydantic settings for environment variables"""
    
    openai_api_key: Optional[str] = None
    cohere_api_key: Optional[str] = None
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_device: str = "cpu"
    reranker_model: str = "ms-marco-MiniLM-L-12-v2"
    chunk_size: int = 750
    chunk_overlap: int = 100
    top_k_retrieval: int = 10
    top_k_final: int = 3
    bm25_weight: float = 0.4
    semantic_weight: float = 0.6
    log_level: str = "INFO"
    
    class Config:
        env_file = ".env"
        case_sensitive = False


# Global configuration instance
_config_manager: Optional[ConfigManager] = None

def get_config_manager() -> ConfigManager:
    """Get or create singleton config manager"""
    global _config_manager
    if _config_manager is None:
        _config_manager = ConfigManager()
    return _config_manager
