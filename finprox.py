#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FinProX Enhanced v4.2 - Complete AI Financial Assistant
Production-Ready System with Ollama Integration, Real-time Data, and Multi-Agent Architecture
Single File Implementation with All Features Working
"""

# ====== CORE IMPORTS ======
import json
import re
import time
import threading
import uuid
import hashlib
import base64
import os
import sys
import logging
import warnings
import tempfile
import random
import io
import csv
import traceback
import sqlite3
import queue
import math
import textwrap
import asyncio
import concurrent.futures
import html
from datetime import datetime, timedelta, date
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Callable, Union, Deque
from collections import defaultdict, deque
from functools import wraps, lru_cache
from itertools import cycle
from contextlib import contextmanager
from enum import Enum

# ====== EXTERNAL DEPENDENCIES WITH GRACEFUL FALLBACKS ======
try:
    import streamlit as st
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    STREAMLIT_AVAILABLE = True
except ImportError:
    STREAMLIT_AVAILABLE = False
    st = None

try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False
    pd = None

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False
    np = None

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False
    yf = None

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False
    requests = None

try:
    from forex_python.converter import CurrencyRates, CurrencyCodes
    FOREX_AVAILABLE = True
except ImportError:
    FOREX_AVAILABLE = False
    CurrencyRates = None
    CurrencyCodes = None

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False
    ollama = None

# ====== CONFIGURATION ======
class Config:
    """Centralized configuration management"""
    
    def __init__(self):
        # Application settings
        self.APP_NAME = "FinProX Enhanced"
        self.APP_VERSION = "4.2"
        self.DEBUG = True
        
        # Database settings
        self.DB_PATH = "finprox_data.db"
        self.DB_TIMEOUT = 30
        self.DB_BACKUP_HOURS = 24
        
        # AI Settings
        self.DEFAULT_OLLAMA_MODEL = "gemma:2b"
        self.FALLBACK_MODELS = ["phi3:mini", "llama3:8b", "mistral:7b"]
        self.OLLAMA_TIMEOUT = 60
        self.OLLAMA_TEMPERATURE = 0.3  # Low for financial accuracy
        
        # API Settings
        self.YFINANCE_TIMEOUT = 10
        self.CURRENCY_CACHE_MINUTES = 30
        self.MAX_API_RETRIES = 3
        
        # Security
        self.SESSION_TIMEOUT_MINUTES = 120
        self.MAX_LOGIN_ATTEMPTS = 5
        self.PASSWORD_MIN_LENGTH = 8
        
        # Financial Settings
        self.DEFAULT_CURRENCY = "INR"
        self.SUPPORTED_CURRENCIES = ["INR", "USD", "EUR", "GBP", "JPY", "CAD", "AUD"]
        self.INDIAN_STOCKS = ["RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS"]
        
        # Indian Tax Settings
        self.TAX_SLABS = {
            "new_regime": {
                "0-300000": 0.0,
                "300001-600000": 0.05,
                "600001-900000": 0.10,
                "900001-1200000": 0.15,
                "1200001-1500000": 0.20,
                "1500001+": 0.30
            },
            "old_regime": {
                "0-250000": 0.0,
                "250001-500000": 0.05,
                "500001-1000000": 0.20,
                "1000000+": 0.30
            }
        }
        
        # Insurance defaults
        self.INSURANCE_TYPES = ["Health", "Life", "Motor", "Home", "Travel"]
        
        # Cache settings
        self.CACHE_EXPIRY_SECONDS = 300
        self.MAX_CACHE_SIZE = 1000
        
        # Logging
        self.LOG_LEVEL = logging.INFO
        self.LOG_FILE = "finprox.log"
        
    def validate(self):
        """Validate configuration"""
        valid = True
        if not self.DEFAULT_OLLAMA_MODEL:
            print("WARNING: No default Ollama model set")
        if not os.path.exists(os.path.dirname(self.DB_PATH)):
            try:
                os.makedirs(os.path.dirname(self.DB_PATH), exist_ok=True)
            except:
                print(f"WARNING: Cannot create directory for {self.DB_PATH}")
        return valid

CONFIG = Config()

# ====== ENHANCED LOGGING ======
class ColorFormatter(logging.Formatter):
    """Colorized log formatter"""
    
    COLORS = {
        'DEBUG': '\033[36m',     # Cyan
        'INFO': '\033[32m',      # Green
        'WARNING': '\033[33m',   # Yellow
        'ERROR': '\033[31m',     # Red
        'CRITICAL': '\033[35m',  # Magenta
        'RESET': '\033[0m'
    }
    
    def format(self, record):
        log_color = self.COLORS.get(record.levelname, self.COLORS['RESET'])
        message = super().format(record)
        return f"{log_color}{message}{self.COLORS['RESET']}"

def setup_logging():
    """Setup comprehensive logging"""
    logger = logging.getLogger("FinProX")
    logger.setLevel(CONFIG.LOG_LEVEL)
    
    # Clear existing handlers
    logger.handlers.clear()
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(CONFIG.LOG_LEVEL)
    console_formatter = ColorFormatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)
    
    # File handler
    file_handler = logging.FileHandler(CONFIG.LOG_FILE, encoding='utf-8')
    file_handler.setLevel(CONFIG.LOG_LEVEL)
    file_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s'
    )
    file_handler.setFormatter(file_formatter)
    logger.addHandler(file_handler)
    
    # Suppress noisy library logs
    for lib in ['urllib3', 'requests', 'yfinance']:
        logging.getLogger(lib).setLevel(logging.WARNING)
    
    return logger

logger = setup_logging()
logger.info(f"🚀 {CONFIG.APP_NAME} v{CONFIG.APP_VERSION} starting...")

# ====== DATABASE MANAGEMENT ======
class DatabaseManager:
    """SQLite database manager with thread safety"""
    
    def __init__(self, db_path=None):
        self.db_path = db_path or CONFIG.DB_PATH
        self._connection = None
        self._lock = threading.RLock()
        self._initialize_db()
    
    def _initialize_db(self):
        """Initialize database with all required tables"""
        try:
            with self._lock:
                conn = self._get_connection()
                cursor = conn.cursor()
                
                # Users table
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS users (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        username TEXT UNIQUE NOT NULL,
                        email TEXT UNIQUE NOT NULL,
                        password_hash TEXT NOT NULL,
                        full_name TEXT,
                        phone TEXT,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        last_login TIMESTAMP,
                        is_active BOOLEAN DEFAULT 1,
                        is_admin BOOLEAN DEFAULT 0,
                        preferences TEXT DEFAULT '{}',
                        UNIQUE(username),
                        UNIQUE(email)
                    )
                ''')
                
                # User profiles
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS user_profiles (
                        user_id INTEGER PRIMARY KEY,
                        age INTEGER,
                        income REAL,
                        occupation TEXT,
                        risk_tolerance TEXT CHECK(risk_tolerance IN ('low', 'medium', 'high')),
                        investment_goals TEXT,
                        financial_knowledge TEXT CHECK(financial_knowledge IN ('beginner', 'intermediate', 'advanced')),
                        currency TEXT DEFAULT 'INR',
                        tax_regime TEXT DEFAULT 'new_regime',
                        FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
                    )
                ''')
                
                # Portfolios
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS portfolios (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id INTEGER NOT NULL,
                        name TEXT NOT NULL,
                        description TEXT,
                        holdings TEXT DEFAULT '{}',
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
                    )
                ''')
                
                # Transactions
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS transactions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id INTEGER NOT NULL,
                        type TEXT CHECK(type IN ('income', 'expense', 'investment', 'transfer')),
                        category TEXT,
                        amount REAL NOT NULL,
                        currency TEXT DEFAULT 'INR',
                        description TEXT,
                        date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        tags TEXT DEFAULT '[]',
                        FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
                    )
                ''')
                
                # Financial goals
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS financial_goals (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id INTEGER NOT NULL,
                        name TEXT NOT NULL,
                        goal_type TEXT CHECK(goal_type IN ('savings', 'investment', 'debt', 'retirement', 'other')),
                        target_amount REAL NOT NULL,
                        current_amount REAL DEFAULT 0,
                        target_date DATE,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        status TEXT CHECK(status IN ('active', 'completed', 'failed')) DEFAULT 'active',
                        FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
                    )
                ''')
                
                # AI interactions
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS ai_interactions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id INTEGER NOT NULL,
                        interaction_type TEXT NOT NULL,
                        input_text TEXT,
                        output_text TEXT,
                        model_used TEXT,
                        tokens_used INTEGER DEFAULT 0,
                        response_time REAL,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
                    )
                ''')
                
                # Stock watchlist
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS stock_watchlist (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id INTEGER NOT NULL,
                        symbol TEXT NOT NULL,
                        added_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        notes TEXT,
                        UNIQUE(user_id, symbol),
                        FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
                    )
                ''')
                
                # Insurance policies
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS insurance_policies (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id INTEGER NOT NULL,
                        policy_type TEXT NOT NULL,
                        provider TEXT,
                        policy_number TEXT,
                        premium_amount REAL,
                        coverage_amount REAL,
                        start_date DATE,
                        end_date DATE,
                        details TEXT,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
                    )
                ''')
                
                # Tax records
                cursor.execute('''
                    CREATE TABLE IF NOT EXISTS tax_records (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        user_id INTEGER NOT NULL,
                        financial_year TEXT NOT NULL,
                        total_income REAL,
                        deductions REAL,
                        taxable_income REAL,
                        tax_paid REAL,
                        filing_status TEXT,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
                    )
                ''')
                
                # Create indexes
                cursor.execute('CREATE INDEX IF NOT EXISTS idx_users_email ON users(email)')
                cursor.execute('CREATE INDEX IF NOT EXISTS idx_transactions_user_date ON transactions(user_id, date)')
                cursor.execute('CREATE INDEX IF NOT EXISTS idx_ai_interactions_user_type ON ai_interactions(user_id, interaction_type)')
                
                conn.commit()
                logger.info("✅ Database initialized successfully")
                
        except Exception as e:
            logger.error(f"❌ Database initialization failed: {e}")
            raise
    
    def _get_connection(self):
        """Get database connection with thread safety"""
        if self._connection is None:
            self._connection = sqlite3.connect(
                self.db_path,
                timeout=CONFIG.DB_TIMEOUT,
                check_same_thread=False
            )
            self._connection.row_factory = sqlite3.Row
            # Enable foreign keys
            self._connection.execute("PRAGMA foreign_keys = ON")
            # Enable WAL mode for better concurrency
            self._connection.execute("PRAGMA journal_mode = WAL")
        return self._connection
    
    @contextmanager
    def get_cursor(self):
        """Context manager for database cursor"""
        with self._lock:
            conn = self._get_connection()
            cursor = conn.cursor()
            try:
                yield cursor
                conn.commit()
            except Exception as e:
                conn.rollback()
                raise e
            finally:
                cursor.close()
    
    def execute_query(self, query, params=None, fetch_one=False, fetch_all=False):
        """Execute SQL query with proper error handling"""
        try:
            with self.get_cursor() as cursor:
                if params:
                    cursor.execute(query, params)
                else:
                    cursor.execute(query)
                
                if fetch_one:
                    return cursor.fetchone()
                elif fetch_all:
                    return cursor.fetchall()
                else:
                    return cursor.lastrowid
        except Exception as e:
            logger.error(f"Query failed: {e}\nQuery: {query}\nParams: {params}")
            raise
    
    def backup_database(self):
        """Create database backup"""
        try:
            backup_file = f"{self.db_path}.backup.{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            import shutil
            shutil.copy2(self.db_path, backup_file)
            logger.info(f"✅ Database backed up to {backup_file}")
            return backup_file
        except Exception as e:
            logger.error(f"❌ Backup failed: {e}")
            return None
    
    def close(self):
        """Close database connection"""
        if self._connection:
            self._connection.close()
            self._connection = None

# Initialize database
db = DatabaseManager()

# ====== USER MANAGEMENT & AUTHENTICATION ======
class UserManager:
    """Complete user management system"""
    
    def __init__(self, db_manager):
        self.db = db_manager
        self.current_user = None
    
    def hash_password(self, password):
        """Hash password using SHA256 with salt"""
        salt = os.urandom(32)
        key = hashlib.pbkdf2_hmac(
            'sha256',
            password.encode('utf-8'),
            salt,
            100000
        )
        return base64.b64encode(salt + key).decode('utf-8')
    
    def verify_password(self, stored_hash, password):
        """Verify password against stored hash"""
        try:
            decoded = base64.b64decode(stored_hash.encode('utf-8'))
            salt = decoded[:32]
            stored_key = decoded[32:]
            key = hashlib.pbkdf2_hmac(
                'sha256',
                password.encode('utf-8'),
                salt,
                100000
            )
            return stored_key == key
        except:
            return False
    
    def register_user(self, username, email, password, full_name=None, phone=None):
        """Register a new user"""
        # Validation
        if len(password) < CONFIG.PASSWORD_MIN_LENGTH:
            return False, f"Password must be at least {CONFIG.PASSWORD_MIN_LENGTH} characters"
        
        if not re.match(r"[^@]+@[^@]+\.[^@]+", email):
            return False, "Invalid email format"
        
        try:
            password_hash = self.hash_password(password)
            
            query = '''
                INSERT INTO users (username, email, password_hash, full_name, phone, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
            '''
            params = (username, email, password_hash, full_name, phone, datetime.now())
            
            user_id = self.db.execute_query(query, params)
            
            # Create default profile
            profile_query = '''
                INSERT INTO user_profiles (user_id, currency, tax_regime)
                VALUES (?, ?, ?)
            '''
            self.db.execute_query(profile_query, (user_id, CONFIG.DEFAULT_CURRENCY, 'new_regime'))
            
            logger.info(f"✅ User registered: {username}")
            return True, "Registration successful"
            
        except sqlite3.IntegrityError as e:
            if "username" in str(e):
                return False, "Username already exists"
            elif "email" in str(e):
                return False, "Email already registered"
            return False, "Registration failed"
        except Exception as e:
            logger.error(f"Registration error: {e}")
            return False, "Registration failed"
    
    def login_user(self, username_or_email, password):
        """Authenticate user"""
        try:
            # Try username first, then email
            query = '''
                SELECT id, username, email, password_hash, is_active 
                FROM users 
                WHERE username = ? OR email = ?
            '''
            user = self.db.execute_query(query, (username_or_email, username_or_email), fetch_one=True)
            
            if not user:
                return False, "Invalid credentials"
            
            if not user['is_active']:
                return False, "Account is deactivated"
            
            if not self.verify_password(user['password_hash'], password):
                return False, "Invalid credentials"
            
            # Update last login
            update_query = '''
                UPDATE users 
                SET last_login = ? 
                WHERE id = ?
            '''
            self.db.execute_query(update_query, (datetime.now(), user['id']))
            
            # Load user profile
            profile_query = '''
                SELECT * FROM user_profiles WHERE user_id = ?
            '''
            profile = self.db.execute_query(profile_query, (user['id'],), fetch_one=True)
            
            self.current_user = {
                'id': user['id'],
                'username': user['username'],
                'email': user['email'],
                'full_name': user['full_name'],
                'profile': dict(profile) if profile else {}
            }
            
            logger.info(f"✅ User logged in: {user['username']}")
            return True, "Login successful"
            
        except Exception as e:
            logger.error(f"Login error: {e}")
            return False, "Login failed"
    
    def logout_user(self):
        """Logout current user"""
        self.current_user = None
        logger.info("✅ User logged out")
    
    def update_profile(self, user_id, **kwargs):
        """Update user profile"""
        try:
            allowed_fields = ['age', 'income', 'occupation', 'risk_tolerance', 
                            'investment_goals', 'financial_knowledge', 'currency', 'tax_regime']
            
            updates = []
            params = []
            
            for field, value in kwargs.items():
                if field in allowed_fields and value is not None:
                    updates.append(f"{field} = ?")
                    params.append(value)
            
            if updates:
                params.append(user_id)
                query = f'''
                    UPDATE user_profiles 
                    SET {', '.join(updates)}
                    WHERE user_id = ?
                '''
                self.db.execute_query(query, params)
            
            return True, "Profile updated"
            
        except Exception as e:
            logger.error(f"Profile update error: {e}")
            return False, "Update failed"
    
    def get_user_portfolios(self, user_id):
        """Get user portfolios"""
        query = '''
            SELECT * FROM portfolios 
            WHERE user_id = ?
            ORDER BY updated_at DESC
        '''
        return self.db.execute_query(query, (user_id,), fetch_all=True)
    
    def add_transaction(self, user_id, type_, category, amount, description=None, currency=None, tags=None):
        """Add a financial transaction"""
        try:
            query = '''
                INSERT INTO transactions 
                (user_id, type, category, amount, currency, description, date, tags)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            '''
            params = (
                user_id, type_, category, amount, 
                currency or CONFIG.DEFAULT_CURRENCY, 
                description, datetime.now(), 
                json.dumps(tags or [])
            )
            
            self.db.execute_query(query, params)
            return True, "Transaction added"
            
        except Exception as e:
            logger.error(f"Transaction error: {e}")
            return False, "Failed to add transaction"
    
    def get_financial_summary(self, user_id, days=30):
        """Get financial summary for user"""
        try:
            # Get income
            income_query = '''
                SELECT COALESCE(SUM(amount), 0) as total
                FROM transactions 
                WHERE user_id = ? 
                AND type = 'income'
                AND date >= datetime('now', ?)
            '''
            income = self.db.execute_query(
                income_query, 
                (user_id, f'-{days} days'), 
                fetch_one=True
            )['total']
            
            # Get expenses
            expense_query = '''
                SELECT COALESCE(SUM(amount), 0) as total
                FROM transactions 
                WHERE user_id = ? 
                AND type = 'expense'
                AND date >= datetime('now', ?)
            '''
            expenses = self.db.execute_query(
                expense_query, 
                (user_id, f'-{days} days'), 
                fetch_one=True
            )['total']
            
            # Get savings rate
            savings = income - expenses
            savings_rate = (savings / income * 100) if income > 0 else 0
            
            # Get top expense categories
            category_query = '''
                SELECT category, SUM(amount) as total
                FROM transactions 
                WHERE user_id = ? 
                AND type = 'expense'
                AND date >= datetime('now', ?)
                GROUP BY category
                ORDER BY total DESC
                LIMIT 5
            '''
            top_categories = self.db.execute_query(
                category_query, 
                (user_id, f'-{days} days'), 
                fetch_all=True
            )
            
            return {
                'income': float(income),
                'expenses': float(expenses),
                'savings': float(savings),
                'savings_rate': float(savings_rate),
                'top_categories': [dict(cat) for cat in top_categories],
                'period_days': days
            }
            
        except Exception as e:
            logger.error(f"Financial summary error: {e}")
            return {}

# Initialize user manager
user_manager = UserManager(db)

# ====== OLLAMA AI INTEGRATION ======
class OllamaManager:
    """Enhanced Ollama manager with fallbacks and optimization"""
    
    def __init__(self):
        self.available_models = []
        self.active_model = CONFIG.DEFAULT_OLLAMA_MODEL
        self.client = None
        self.cache = {}
        self.response_times = {}
        self._initialize()
    
    def _initialize(self):
        """Initialize Ollama connection"""
        try:
            if OLLAMA_AVAILABLE:
                self.client = ollama.Client()
                self._discover_models()
            else:
                logger.warning("Ollama library not available, using subprocess fallback")
            
            logger.info(f"✅ Ollama initialized with model: {self.active_model}")
            
        except Exception as e:
            logger.error(f"❌ Ollama initialization failed: {e}")
            self.available_models = CONFIG.FALLBACK_MODELS
    
    def _discover_models(self):
        """Discover available Ollama models"""
        try:
            if self.client:
                models = self.client.list()
                if models and 'models' in models:
                    self.available_models = [m['name'] for m in models['models']]
                else:
                    self.available_models = []
            
            if not self.available_models:
                # Try subprocess
                import subprocess
                try:
                    result = subprocess.run(
                        ['ollama', 'list'],
                        capture_output=True,
                        text=True,
                        timeout=5
                    )
                    if result.returncode == 0:
                        lines = result.stdout.strip().split('\n')[1:]  # Skip header
                        self.available_models = [line.split()[0] for line in lines if line]
                except:
                    pass
            
            if not self.available_models:
                self.available_models = CONFIG.FALLBACK_MODELS
            
            logger.info(f"📊 Found {len(self.available_models)} models: {self.available_models}")
            
        except Exception as e:
            logger.error(f"Model discovery failed: {e}")
            self.available_models = CONFIG.FALLBACK_MODELS
    
    def _run_subprocess_ollama(self, prompt, model=None, options=None):
        """Run Ollama via subprocess"""
        try:
            import subprocess
            model = model or self.active_model
            
            cmd = ['ollama', 'run', model]
            
            # Add options
            if options and 'temperature' in options:
                cmd.extend(['--temperature', str(options['temperature'])])
            
            result = subprocess.run(
                cmd,
                input=prompt,
                capture_output=True,
                text=True,
                encoding='utf-8',
                errors='ignore',
                timeout=CONFIG.OLLAMA_TIMEOUT
            )
            
            if result.returncode == 0 and result.stdout:
                return result.stdout.strip()
            else:
                return f"Error: {result.stderr.strip() if result.stderr else 'Unknown error'}"
                
        except subprocess.TimeoutExpired:
            return "Error: Request timed out"
        except Exception as e:
            return f"Error: {str(e)}"
    
    def _get_cache_key(self, prompt, model, options):
        """Generate cache key for prompt"""
        key_data = f"{model}:{prompt}:{json.dumps(options or {}, sort_keys=True)}"
        return hashlib.md5(key_data.encode()).hexdigest()
    
    def generate(self, prompt, model=None, options=None, use_cache=True, task_type="general"):
        """Generate response from Ollama with optimization"""
        start_time = time.time()
        model = model or self.active_model
        
        # Set task-specific options
        if options is None:
            options = {}
        
        # Default options
        if 'temperature' not in options:
            if task_type in ["financial", "analysis", "prediction"]:
                options['temperature'] = 0.2  # Low for accuracy
            elif task_type in ["creative", "story"]:
                options['temperature'] = 0.8  # High for creativity
            else:
                options['temperature'] = CONFIG.OLLAMA_TEMPERATURE
        
        if 'max_tokens' not in options:
            options['max_tokens'] = 1500
        
        # Check cache
        cache_key = None
        if use_cache:
            cache_key = self._get_cache_key(prompt, model, options)
            if cache_key in self.cache:
                logger.debug("Using cached response")
                return self.cache[cache_key]
        
        response = None
        last_error = None
        
        # Try different models in order of preference
        models_to_try = [model] + [m for m in CONFIG.FALLBACK_MODELS if m != model]
        
        for try_model in models_to_try:
            try:
                if self.client:
                    # Use Python library
                    response = self.client.generate(
                        model=try_model,
                        prompt=prompt,
                        options=options
                    )
                    if isinstance(response, dict) and 'response' in response:
                        response = response['response']
                    else:
                        response = str(response)
                else:
                    # Use subprocess
                    response = self._run_subprocess_ollama(prompt, try_model, options)
                
                # Check if response is valid
                if response and not response.startswith("Error:"):
                    break
                else:
                    last_error = response
                    
            except Exception as e:
                last_error = str(e)
                logger.warning(f"Model {try_model} failed: {e}")
                continue
        
        # If all models fail, provide fallback response
        if not response or response.startswith("Error:"):
            response = self._get_fallback_response(prompt, task_type)
            last_error = None
        
        # Clean response
        response = response.strip()
        
        # Cache successful response
        if use_cache and cache_key and response and not response.startswith("Error:"):
            self.cache[cache_key] = response
            # Limit cache size
            if len(self.cache) > CONFIG.MAX_CACHE_SIZE:
                self.cache.pop(next(iter(self.cache)))
        
        # Record response time
        response_time = time.time() - start_time
        self.response_times[model] = self.response_times.get(model, []) + [response_time]
        
        # Log interaction
        if user_manager.current_user and last_error is None:
            try:
                query = '''
                    INSERT INTO ai_interactions 
                    (user_id, interaction_type, input_text, output_text, model_used, response_time)
                    VALUES (?, ?, ?, ?, ?, ?)
                '''
                db.execute_query(query, (
                    user_manager.current_user['id'],
                    task_type,
                    prompt[:500],  # Truncate long prompts
                    response[:1000],  # Truncate long responses
                    model,
                    response_time
                ))
            except:
                pass
        
        return response
    
    def _get_fallback_response(self, prompt, task_type):
        """Get fallback response when Ollama fails"""
        prompt_lower = prompt.lower()
        
        if task_type == "financial_advice":
            return """Based on general financial principles:

1. **Emergency Fund**: Maintain 3-6 months of expenses in liquid savings
2. **Diversification**: Spread investments across different asset classes
3. **Tax Efficiency**: Utilize tax-saving instruments (ELSS, PPF, NPS in India)
4. **Regular Review**: Monitor investments quarterly, adjust annually

*Note: This is general advice. Consult a certified financial advisor for personalized guidance.*"""

        elif task_type == "stock_analysis":
            return """Stock Analysis Framework:

1. **Fundamentals**: Review financial statements, debt levels, profitability
2. **Valuation**: Check P/E, P/B ratios compared to industry averages
3. **Technical**: Analyze price trends, support/resistance levels
4. **Sentiment**: Consider market news, analyst recommendations
5. **Risk**: Assess volatility, beta, downside potential

Always conduct thorough research before investing."""

        elif task_type == "insurance":
            return """Insurance Policy Checklist:

✓ **Coverage Amount**: Adequate for your needs
✓ **Premium Affordability**: Fits your budget
✓ **Exclusions**: Understand what's not covered
✓ **Claim Process**: Simple and documented
✓ **Company Reputation**: Strong claim settlement ratio
✓ **Policy Term**: Aligns with your requirements

Compare multiple policies before deciding."""

        elif task_type == "tax":
            return """Indian Tax Planning Basics:

**New Regime (Default)**: Lower rates, fewer deductions
**Old Regime**: Higher rates, more deductions available

**Common Deductions**:
• Section 80C: ₹1.5L (ELSS, PPF, Life Insurance, Home Loan Principal)
• Section 80D: Health Insurance (₹25k-₹75k)
• HRA, Home Loan Interest (Section 24)
• Standard Deduction: ₹50,000

*Consult a tax professional for your specific situation.*"""

        # General responses
        if any(word in prompt_lower for word in ['hello', 'hi', 'hey', 'greetings']):
            return "Hello! I'm FinProX AI Assistant. How can I help you with your finances today?"
        
        if any(word in prompt_lower for word in ['invest', 'stock', 'portfolio', 'mutual fund']):
            return "For investments, I recommend starting with a diversified portfolio. Consider index funds for low-cost broad market exposure. In India, options include Nifty 50 index funds, PPF, and ELSS for tax savings."
        
        if any(word in prompt_lower for word in ['save', 'budget', 'expense', 'spending']):
            return "For savings, aim to save at least 20% of your income. Track expenses using the 50/30/20 rule: 50% needs, 30% wants, 20% savings/investments. Use apps to monitor spending patterns."
        
        if any(word in prompt_lower for word in ['retire', 'retirement']):
            return "For retirement planning in India, start early. Consider NPS for additional tax benefits, build a corpus of 25-30 times your annual expenses, and account for inflation. Diversify across equity, debt, and gold."
        
        return "I'm here to help with your financial questions. Please ask me anything about personal finance, investments, insurance, taxes, or financial planning."

# Initialize Ollama manager
ollama_manager = OllamaManager()

# ====== FINANCIAL DATA SERVICES ======
class FinancialDataService:
    """Service for fetching and processing financial data"""
    
    def __init__(self):
        self.cache = {}
        self.cache_timestamps = {}
    
    def _get_cache(self, key, expiry_minutes=5):
        """Get cached data if valid"""
        if key in self.cache:
            timestamp = self.cache_timestamps.get(key, 0)
            if time.time() - timestamp < expiry_minutes * 60:
                return self.cache[key]
        return None
    
    def _set_cache(self, key, data):
        """Cache data with timestamp"""
        self.cache[key] = data
        self.cache_timestamps[key] = time.time()
    
    def get_stock_data(self, symbol, period="1mo", interval="1d"):
        """Get stock data from yfinance"""
        cache_key = f"stock_{symbol}_{period}_{interval}"
        cached = self._get_cache(cache_key, 5)
        if cached:
            return cached
        
        if not YFINANCE_AVAILABLE:
            logger.warning("yfinance not available, returning mock data")
            return self._get_mock_stock_data(symbol)
        
        try:
            stock = yf.Ticker(symbol)
            hist = stock.history(period=period, interval=interval)
            
            if hist.empty:
                return self._get_mock_stock_data(symbol)
            
            info = stock.info
            
            data = {
                'symbol': symbol,
                'company_name': info.get('longName', symbol),
                'current_price': hist['Close'].iloc[-1] if len(hist) > 0 else 0,
                'previous_close': info.get('previousClose', 0),
                'open_price': hist['Open'].iloc[-1] if len(hist) > 0 else 0,
                'day_high': hist['High'].iloc[-1] if len(hist) > 0 else 0,
                'day_low': hist['Low'].iloc[-1] if len(hist) > 0 else 0,
                'volume': int(hist['Volume'].iloc[-1]) if len(hist) > 0 else 0,
                'market_cap': info.get('marketCap', 0),
                'pe_ratio': info.get('trailingPE', 0),
                'dividend_yield': info.get('dividendYield', 0),
                '52_week_high': info.get('fiftyTwoWeekHigh', 0),
                '52_week_low': info.get('fiftyTwoWeekLow', 0),
                'currency': info.get('currency', 'INR'),
                'history': hist.to_dict('records') if PANDAS_AVAILABLE else [],
                'last_updated': datetime.now().isoformat()
            }
            
            # Calculate daily change
            if len(hist) > 1:
                prev_close = hist['Close'].iloc[-2]
                current_close = hist['Close'].iloc[-1]
                data['change'] = current_close - prev_close
                data['change_percent'] = (data['change'] / prev_close * 100) if prev_close != 0 else 0
            else:
                data['change'] = 0
                data['change_percent'] = 0
            
            self._set_cache(cache_key, data)
            return data
            
        except Exception as e:
            logger.error(f"Stock data error for {symbol}: {e}")
            return self._get_mock_stock_data(symbol)
    
    def _get_mock_stock_data(self, symbol):
        """Generate mock stock data for testing"""
        import random
        base_price = random.uniform(100, 5000)
        change = random.uniform(-50, 50)
        
        return {
            'symbol': symbol,
            'company_name': f"Mock Company {symbol}",
            'current_price': base_price,
            'previous_close': base_price - change,
            'open_price': base_price - random.uniform(10, 30),
            'day_high': base_price + random.uniform(5, 20),
            'day_low': base_price - random.uniform(5, 20),
            'volume': random.randint(100000, 10000000),
            'market_cap': random.uniform(1e9, 1e12),
            'pe_ratio': random.uniform(10, 30),
            'dividend_yield': random.uniform(0.5, 3.0),
            '52_week_high': base_price * 1.2,
            '52_week_low': base_price * 0.8,
            'currency': 'INR',
            'change': change,
            'change_percent': (change / base_price * 100) if base_price != 0 else 0,
            'history': [],
            'last_updated': datetime.now().isoformat(),
            'note': 'Mock data - install yfinance for real data'
        }
    
    def get_multiple_stocks(self, symbols, period="1mo"):
        """Get data for multiple stocks"""
        results = {}
        for symbol in symbols:
            results[symbol] = self.get_stock_data(symbol, period)
        return results
    
    def get_currency_rate(self, from_currency, to_currency):
        """Get currency exchange rate"""
        cache_key = f"currency_{from_currency}_{to_currency}"
        cached = self._get_cache(cache_key, CONFIG.CURRENCY_CACHE_MINUTES)
        if cached:
            return cached
        
        # Try forex-python first
        if FOREX_AVAILABLE:
            try:
                cr = CurrencyRates()
                rate = cr.get_rate(from_currency, to_currency)
                data = {
                    'from': from_currency,
                    'to': to_currency,
                    'rate': rate,
                    'last_updated': datetime.now().isoformat(),
                    'source': 'forex-python'
                }
                self._set_cache(cache_key, data)
                return data
            except:
                pass
        
        # Fallback to API or fixed rates
        fixed_rates = {
            'USD': {'INR': 83.0, 'EUR': 0.92, 'GBP': 0.79, 'JPY': 147.5},
            'INR': {'USD': 0.012, 'EUR': 0.011, 'GBP': 0.0095, 'JPY': 1.78},
            'EUR': {'USD': 1.09, 'INR': 90.0, 'GBP': 0.86, 'JPY': 160.0},
        }
        
        rate = fixed_rates.get(from_currency, {}).get(to_currency, 1.0)
        data = {
            'from': from_currency,
            'to': to_currency,
            'rate': rate,
            'last_updated': datetime.now().isoformat(),
            'source': 'fixed_rate',
            'note': 'Using fixed rates - install forex-python for real-time rates'
        }
        
        self._set_cache(cache_key, data)
        return data
    
    def convert_currency(self, amount, from_currency, to_currency):
        """Convert currency amount"""
        rate_data = self.get_currency_rate(from_currency, to_currency)
        converted = amount * rate_data['rate']
        
        return {
            'amount': amount,
            'from_currency': from_currency,
            'to_currency': to_currency,
            'rate': rate_data['rate'],
            'converted': converted,
            'last_updated': rate_data['last_updated'],
            'source': rate_data.get('source', 'unknown')
        }
    
    def get_market_summary(self):
        """Get market summary for Indian markets"""
        try:
            symbols = ["^NSEI", "^BSESN", "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS"]
            data = {}
            
            for symbol in symbols:
                stock_data = self.get_stock_data(symbol, period="1d")
                if stock_data:
                    data[symbol] = {
                        'price': stock_data['current_price'],
                        'change': stock_data['change'],
                        'change_percent': stock_data['change_percent']
                    }
            
            return {
                'nifty50': data.get("^NSEI", {}),
                'sensex': data.get("^BSESN", {}),
                'top_stocks': {k: v for k, v in data.items() if k not in ["^NSEI", "^BSESN"]},
                'last_updated': datetime.now().isoformat()
            }
            
        except Exception as e:
            logger.error(f"Market summary error: {e}")
            return {}

# Initialize financial data service
financial_data = FinancialDataService()

# ====== AI AGENTS SYSTEM ======
class AIAgent:
    """Base class for AI agents"""
    
    def __init__(self, name, description, capabilities):
        self.name = name
        self.description = description
        self.capabilities = capabilities
    
    def analyze(self, data, context=None):
        """Analyze data with AI"""
        prompt = f"""
        You are {self.name}: {self.description}
        
        Capabilities: {', '.join(self.capabilities)}
        
        Analyze the following data:
        {json.dumps(data, indent=2) if isinstance(data, dict) else str(data)}
        
        {f"Context: {context}" if context else ""}
        
        Provide a structured analysis with clear insights and actionable recommendations.
        """
        
        return ollama_manager.generate(prompt, task_type="analysis")

class FinancialAnalystAgent(AIAgent):
    """Financial analysis agent"""
    
    def __init__(self):
        super().__init__(
            name="Financial Analyst",
            description="Analyzes financial data, identifies trends, and provides insights",
            capabilities=["trend_analysis", "performance_metrics", "financial_health", "comparative_analysis"]
        )
    
    def analyze_portfolio(self, portfolio_data):
        """Analyze investment portfolio"""
        prompt = f"""
        Analyze this investment portfolio:
        {json.dumps(portfolio_data, indent=2)}
        
        Provide analysis covering:
        1. Asset allocation and diversification
        2. Risk assessment (concentration, volatility)
        3. Performance evaluation
        4. Recommendations for optimization
        5. Tax efficiency considerations
        
        Format with clear sections and bullet points.
        """
        
        return ollama_manager.generate(prompt, task_type="financial_analysis")

class InvestmentAdvisorAgent(AIAgent):
    """Investment advisory agent"""
    
    def __init__(self):
        super().__init__(
            name="Investment Advisor",
            description="Provides investment recommendations and portfolio optimization",
            capabilities=["asset_allocation", "risk_assessment", "goal_based_planning", "market_timing"]
        )
    
    def recommend_investment(self, user_profile, amount, horizon, risk_tolerance):
        """Recommend investments based on user profile"""
        prompt = f"""
        User Profile:
        - Amount to invest: {amount}
        - Investment horizon: {horizon}
        - Risk tolerance: {risk_tolerance}
        - Additional info: {json.dumps(user_profile, indent=2)}
        
        Provide investment recommendations for Indian investors:
        1. Asset allocation breakdown
        2. Specific investment options (stocks, mutual funds, bonds, etc.)
        3. Expected returns and risks
        4. Tax implications
        5. Monitoring and rebalancing strategy
        
        Consider Indian financial instruments like ELSS, PPF, NPS, etc.
        """
        
        return ollama_manager.generate(prompt, task_type="investment_advice")

class TaxOptimizerAgent(AIAgent):
    """Tax optimization agent for India"""
    
    def __init__(self):
        super().__init__(
            name="Tax Optimizer",
            description="Optimizes tax savings for Indian taxpayers",
            capabilities=["tax_calculation", "deduction_planning", "regime_selection", "investment_optimization"]
        )
    
    def calculate_tax(self, income, deductions=0, regime="new_regime", additional_info=None):
        """Calculate tax liability"""
        # First calculate using rules
        tax_slabs = CONFIG.TAX_SLABS.get(regime, CONFIG.TAX_SLABS["new_regime"])
        taxable_income = income - deductions
        
        tax = 0
        remaining_income = taxable_income
        
        for slab_range, rate in tax_slabs.items():
            min_income, max_income = self._parse_slab_range(slab_range)
            
            if remaining_income <= 0:
                break
            
            slab_amount = min(remaining_income, max_income - min_income + 1)
            if slab_amount > 0:
                tax += slab_amount * rate
                remaining_income -= slab_amount
        
        # Add cess
        cess = tax * 0.04  # 4% health and education cess
        total_tax = tax + cess
        
        # Get AI insights
        ai_insights = self._get_tax_insights(income, deductions, regime, total_tax, additional_info)
        
        return {
            'gross_income': income,
            'deductions': deductions,
            'taxable_income': taxable_income,
            'tax_before_cess': tax,
            'cess': cess,
            'total_tax': total_tax,
            'effective_tax_rate': (total_tax / income * 100) if income > 0 else 0,
            'regime': regime,
            'ai_insights': ai_insights
        }
    
    def _parse_slab_range(self, slab_range):
        """Parse tax slab range string"""
        if "-" in slab_range:
            min_str, max_str = slab_range.split("-")
            min_income = float(min_str) if min_str != "0" else 0
            max_income = float(max_str) if max_str != "+" else float('inf')
        else:
            min_income = 0
            max_income = float('inf')
        return min_income, max_income
    
    def _get_tax_insights(self, income, deductions, regime, tax_amount, additional_info):
        """Get AI insights for tax optimization"""
        prompt = f"""
        Tax Analysis for Indian Taxpayer:
        
        Income: ₹{income:,.2f}
        Deductions: ₹{deductions:,.2f}
        Tax Regime: {regime}
        Calculated Tax: ₹{tax_amount:,.2f}
        
        Additional Information: {json.dumps(additional_info or {}, indent=2)}
        
        Provide tax optimization insights:
        1. Whether current regime is optimal
        2. Potential deductions missed
        3. Investment options for tax saving (Section 80C, 80D, HRA, etc.)
        4. Estimated savings possible
        5. Action items for next financial year
        
        Focus on Indian tax laws and instruments.
        """
        
        return ollama_manager.generate(prompt, task_type="tax_advice")

class InsuranceAnalyzerAgent(AIAgent):
    """Insurance policy analysis agent"""
    
    def __init__(self):
        super().__init__(
            name="Insurance Analyzer",
            description="Analyzes insurance policies and provides recommendations",
            capabilities=["policy_comparison", "coverage_analysis", "premium_optimization", "claim_assistance"]
        )
    
    def analyze_policy(self, policy_text, policy_type="Health", user_profile=None):
        """Analyze insurance policy"""
        prompt = f"""
        Analyze this {policy_type} insurance policy:
        
        Policy Text:
        {policy_text[:2000]}  # Limit text length
        
        User Profile: {json.dumps(user_profile or {}, indent=2)}
        
        Provide analysis covering:
        1. Key coverage areas and limits
        2. Major exclusions to be aware of
        3. Premium competitiveness
        4. Claim settlement process
        5. Gaps in coverage
        6. Recommendations for improvement
        
        Format with clear sections.
        """
        
        return ollama_manager.generate(prompt, task_type="insurance_analysis")
    
    def compare_policies(self, policies):
        """Compare multiple insurance policies"""
        prompt = f"""
        Compare these insurance policies:
        
        {json.dumps(policies, indent=2)}
        
        Create a comparison table covering:
        1. Premium amount
        2. Coverage limits
        3. Exclusions
        4. Claim settlement ratio (if available)
        5. Network hospitals (for health)
        6. Overall value for money
        
        End with a recommendation.
        """
        
        return ollama_manager.generate(prompt, task_type="comparison")

class StockAnalysisAgent(AIAgent):
    """Stock analysis and prediction agent"""
    
    def __init__(self):
        super().__init__(
            name="Stock Analyst",
            description="Analyzes stocks and provides investment insights",
            capabilities=["fundamental_analysis", "technical_analysis", "valuation", "risk_assessment"]
        )
    
    def analyze_stock(self, symbol, period="1y"):
        """Analyze a stock"""
        # Get real data
        stock_data = financial_data.get_stock_data(symbol, period)
        
        if not stock_data:
            return "Could not fetch stock data. Please check the symbol and try again."
        
        prompt = f"""
        Analyze this stock for investment consideration:
        
        Stock: {stock_data.get('company_name', symbol)} ({symbol})
        Current Price: ₹{stock_data.get('current_price', 0):,.2f}
        Change: {stock_data.get('change_percent', 0):+.2f}%
        P/E Ratio: {stock_data.get('pe_ratio', 'N/A')}
        Market Cap: ₹{stock_data.get('market_cap', 0):,.0f}
        52-week Range: ₹{stock_data.get('52_week_low', 0):,.2f} - ₹{stock_data.get('52_week_high', 0):,.2f}
        Dividend Yield: {stock_data.get('dividend_yield', 0):.2f}%
        
        Provide investment analysis covering:
        1. **Fundamental Analysis**: Financial health, growth prospects
        2. **Valuation**: Is it overvalued or undervalued?
        3. **Technical Outlook**: Price trends, support/resistance
        4. **Risk Factors**: Company-specific and market risks
        5. **Investment Recommendation**: Buy/Hold/Sell with reasoning
        6. **Price Targets**: Short-term (1-3 months) and long-term (1 year)
        
        Important: Provide conservative estimates and highlight risks.
        Do not make guarantees about future performance.
        """
        
        return ollama_manager.generate(prompt, task_type="stock_analysis")

class ScamDetectionAgent(AIAgent):
    """Scam and fraud detection agent"""
    
    def __init__(self):
        super().__init__(
            name="Scam Detector",
            description="Detects financial scams and fraudulent schemes",
            capabilities=["fraud_detection", "risk_assessment", "prevention_strategies", "alert_generation"]
        )
    
    def analyze_message(self, message, context=None):
        """Analyze message for scam indicators"""
        prompt = f"""
        Analyze this message for potential scam or fraud indicators:
        
        Message: {message}
        
        Context: {context or "General financial communication"}
        
        Check for:
        1. Urgency or pressure tactics
        2. Requests for personal/financial information
        3. Too-good-to-be-true offers
        4. Unverified sources or contacts
        5. Grammatical errors or poor formatting
        6. Common scam patterns (lottery winnings, inheritance, investment schemes)
        
        Provide:
        1. Risk level (Low/Medium/High)
        2. Scam probability (0-100%)
        3. Specific red flags identified
        4. Recommended action
        5. Prevention tips
        
        Focus on Indian context and common scams in India.
        """
        
        return ollama_manager.generate(prompt, task_type="scam_detection")
    
    def check_investment_scheme(self, scheme_details):
        """Check investment scheme for legitimacy"""
        prompt = f"""
        Evaluate this investment scheme for potential scam indicators:
        
        Scheme Details: {json.dumps(scheme_details, indent=2)}
        
        Check for Ponzi scheme characteristics:
        1. Unrealistically high returns (e.g., >20% monthly)
        2. Lack of transparency about investments
        3. Focus on recruiting new investors
        4. No proper registration with SEBI/RBI
        5. Pressure to invest quickly
        6. Complex or unclear business model
        
        Provide assessment:
        1. Legitimacy rating (Legitimate/Suspicious/Likely Scam)
        2. Regulatory compliance status
        3. Specific concerns
        4. Verification steps
        5. Safe investment alternatives
        
        Reference Indian regulations (SEBI, RBI guidelines).
        """
        
        return ollama_manager.generate(prompt, task_type="scam_detection")

class RetirementPlannerAgent(AIAgent):
    """Retirement planning agent for India"""
    
    def __init__(self):
        super().__init__(
            name="Retirement Planner",
            description="Creates retirement plans for Indian context",
            capabilities=["corpus_calculation", "withdrawal_strategies", "inflation_adjustment", "tax_efficiency"]
        )
    
    def calculate_retirement_corpus(self, current_age, retirement_age, current_expenses, 
                                   inflation_rate=6.0, post_retirement_returns=7.0, 
                                   life_expectancy=85):
        """Calculate required retirement corpus"""
        # Calculate years to retirement
        years_to_retirement = retirement_age - current_age
        
        # Calculate retirement period
        retirement_years = life_expectancy - retirement_age
        
        if years_to_retirement <= 0 or retirement_years <= 0:
            return {"error": "Invalid age parameters"}
        
        # Calculate future expenses at retirement (adjusted for inflation)
        future_annual_expenses = current_expenses * 12 * ((1 + inflation_rate/100) ** years_to_retirement)
        
        # Calculate retirement corpus using present value of annuity formula
        # PV = PMT * [1 - (1 + r)^-n] / r
        # Where r = (1 + post_retirement_returns)/(1 + inflation_rate) - 1
        real_rate = ((1 + post_retirement_returns/100) / (1 + inflation_rate/100)) - 1
        
        if abs(real_rate) < 0.0001:  # Avoid division by zero
            corpus = future_annual_expenses * retirement_years
        else:
            corpus = future_annual_expenses * (1 - (1 + real_rate) ** -retirement_years) / real_rate
        
        # Get AI recommendations
        recommendations = self._get_retirement_recommendations(
            current_age, retirement_age, corpus, current_expenses
        )
        
        return {
            'current_age': current_age,
            'retirement_age': retirement_age,
            'current_monthly_expenses': current_expenses,
            'future_annual_expenses_at_retirement': future_annual_expenses,
            'required_corpus': corpus,
            'years_to_retirement': years_to_retirement,
            'retirement_years': retirement_years,
            'inflation_rate': inflation_rate,
            'post_retirement_returns': post_retirement_returns,
            'monthly_saving_needed': corpus / (years_to_retirement * 12),
            'recommendations': recommendations
        }
    
    def _get_retirement_recommendations(self, current_age, retirement_age, corpus, expenses):
        """Get AI recommendations for retirement planning"""
        prompt = f"""
        Retirement Planning Recommendations for Indian Investor:
        
        Current Age: {current_age}
        Planned Retirement Age: {retirement_age}
        Required Corpus: ₹{corpus:,.0f}
        Current Monthly Expenses: ₹{expenses:,.0f}
        
        Provide actionable recommendations:
        1. **Investment Strategy**: Asset allocation mix (equity, debt, gold, real estate)
        2. **Specific Instruments**: NPS, PPF, EPF, Mutual Funds, Stocks
        3. **Tax Optimization**: EEE instruments, Section 80C benefits
        4. **Risk Management**: Adjusting risk as retirement approaches
        5. **Contingency Planning**: Healthcare, emergency fund
        6. **Withdrawal Strategy**: Systematic withdrawal plan post-retirement
        
        Focus on Indian financial products and tax implications.
        """
        
        return ollama_manager.generate(prompt, task_type="retirement_planning")

class BudgetPlannerAgent(AIAgent):
    """Budget planning and expense analysis agent"""
    
    def __init__(self):
        super().__init__(
            name="Budget Planner",
            description="Creates and analyzes budgets",
            capabilities=["expense_tracking", "savings_optimization", "debt_management", "goal_based_budgeting"]
        )
    
    def create_budget(self, income, expenses, financial_goals=None):
        """Create a personalized budget"""
        prompt = f"""
        Create a comprehensive budget plan:
        
        Monthly Income: ₹{income:,.2f}
        
        Current Monthly Expenses:
        {json.dumps(expenses, indent=2)}
        
        Financial Goals: {json.dumps(financial_goals or [], indent=2)}
        
        Create a budget following the 50/30/20 rule (adjusted for Indian context):
        1. **Needs (50%)**: Essential expenses (rent, food, utilities, transportation)
        2. **Wants (30%)**: Discretionary spending (entertainment, dining out, shopping)
        3. **Savings & Investments (20%)**: Future goals, emergency fund, investments
        
        Provide:
        1. Recommended allocation for each category
        2. Specific savings tips
        3. Expense reduction strategies
        4. Investment recommendations for savings portion
        5. Monthly tracking checklist
        
        Include Indian-specific considerations (e.g., household help, festivals, family obligations).
        """
        
        return ollama_manager.generate(prompt, task_type="budget_planning")
    
    def analyze_spending(self, expense_data, period="monthly"):
        """Analyze spending patterns"""
        prompt = f"""
        Analyze spending patterns and provide optimization suggestions:
        
        Expense Data ({period}):
        {json.dumps(expense_data, indent=2)}
        
        Provide analysis covering:
        1. **Spending Trends**: Largest categories, unusual spikes
        2. **Savings Opportunities**: Areas for reduction
        3. **Budget Compliance**: How well spending aligns with budget
        4. **Actionable Recommendations**: Specific changes to make
        5. **Goal Progress**: Impact on financial goals
        
        Focus on practical, implementable suggestions.
        """
        
        return ollama_manager.generate(prompt, task_type="spending_analysis")

# ====== AGENT MANAGER ======
class AgentManager:
    """Manages all AI agents"""
    
    def __init__(self):
        self.agents = {}
        self._initialize_agents()
    
    def _initialize_agents(self):
        """Initialize all AI agents"""
        self.agents = {
            'financial_analyst': FinancialAnalystAgent(),
            'investment_advisor': InvestmentAdvisorAgent(),
            'tax_optimizer': TaxOptimizerAgent(),
            'insurance_analyzer': InsuranceAnalyzerAgent(),
            'stock_analyst': StockAnalysisAgent(),
            'scam_detector': ScamDetectionAgent(),
            'retirement_planner': RetirementPlannerAgent(),
            'budget_planner': BudgetPlannerAgent()
        }
    
    def get_agent(self, agent_name):
        """Get specific agent"""
        return self.agents.get(agent_name)
    
    def list_agents(self):
        """List all available agents"""
        return [
            {
                'name': agent.name,
                'description': agent.description,
                'capabilities': agent.capabilities
            }
            for agent in self.agents.values()
        ]
    
    def execute_agent(self, agent_name, task, data):
        """Execute agent on specific task"""
        agent = self.get_agent(agent_name)
        if not agent:
            return f"Agent '{agent_name}' not found. Available agents: {', '.join(self.agents.keys())}"
        
        try:
            # Map task to agent method
            if agent_name == 'financial_analyst':
                if task == 'analyze_portfolio':
                    return agent.analyze_portfolio(data)
                else:
                    return agent.analyze(data)
            
            elif agent_name == 'investment_advisor':
                if task == 'recommend_investment':
                    return agent.recommend_investment(
                        data.get('user_profile', {}),
                        data.get('amount', 0),
                        data.get('horizon', 'long_term'),
                        data.get('risk_tolerance', 'medium')
                    )
                else:
                    return agent.analyze(data)
            
            elif agent_name == 'tax_optimizer':
                if task == 'calculate_tax':
                    return agent.calculate_tax(
                        data.get('income', 0),
                        data.get('deductions', 0),
                        data.get('regime', 'new_regime'),
                        data.get('additional_info', {})
                    )
                else:
                    return agent.analyze(data)
            
            elif agent_name == 'insurance_analyzer':
                if task == 'analyze_policy':
                    return agent.analyze_policy(
                        data.get('policy_text', ''),
                        data.get('policy_type', 'Health'),
                        data.get('user_profile', {})
                    )
                elif task == 'compare_policies':
                    return agent.compare_policies(data.get('policies', []))
                else:
                    return agent.analyze(data)
            
            elif agent_name == 'stock_analyst':
                if task == 'analyze_stock':
                    return agent.analyze_stock(
                        data.get('symbol', 'RELIANCE.NS'),
                        data.get('period', '1y')
                    )
                else:
                    return agent.analyze(data)
            
            elif agent_name == 'scam_detector':
                if task == 'analyze_message':
                    return agent.analyze_message(
                        data.get('message', ''),
                        data.get('context', '')
                    )
                elif task == 'check_investment_scheme':
                    return agent.check_investment_scheme(data.get('scheme_details', {}))
                else:
                    return agent.analyze(data)
            
            elif agent_name == 'retirement_planner':
                if task == 'calculate_corpus':
                    return agent.calculate_retirement_corpus(
                        data.get('current_age', 30),
                        data.get('retirement_age', 60),
                        data.get('current_expenses', 50000),
                        data.get('inflation_rate', 6.0),
                        data.get('post_retirement_returns', 7.0),
                        data.get('life_expectancy', 85)
                    )
                else:
                    return agent.analyze(data)
            
            elif agent_name == 'budget_planner':
                if task == 'create_budget':
                    return agent.create_budget(
                        data.get('income', 0),
                        data.get('expenses', {}),
                        data.get('financial_goals', [])
                    )
                elif task == 'analyze_spending':
                    return agent.analyze_spending(
                        data.get('expense_data', {}),
                        data.get('period', 'monthly')
                    )
                else:
                    return agent.analyze(data)
            
            # Default to generic analysis
            return agent.analyze(data)
            
        except Exception as e:
            logger.error(f"Agent execution failed: {e}")
            return f"Error: {str(e)}\n\nPlease try again with different parameters."

# Initialize agent manager
agent_manager = AgentManager()

# ====== MULTILINGUAL SUPPORT ======
class MultilingualSupport:
    """Multilingual support for Indian languages"""
    
    def __init__(self):
        self.supported_languages = {
            'en': 'English',
            'hi': 'Hindi',
            'ta': 'Tamil',
            'te': 'Telugu',
            'kn': 'Kannada',
            'ml': 'Malayalam',
            'bn': 'Bengali',
            'mr': 'Marathi',
            'gu': 'Gujarati',
            'pa': 'Punjabi'
        }
        self.detected_language = 'en'
    
    def detect_language(self, text):
        """Simple language detection for Indian languages"""
        if not text or len(text.strip()) < 10:
            return 'en'
        
        text_lower = text.lower()
        
        # Hindi detection (Devanagari script)
        if any(char in text for char in ['ा', 'ी', 'ु', 'ू', 'े', 'ै', 'ो', 'ौ', 'ं', 'ः']):
            return 'hi'
        
        # Tamil detection
        if any(char in text for char in ['ா', 'ி', 'ீ', 'ு', 'ூ', 'ெ', 'ே', 'ை', 'ொ', 'ோ', 'ௌ']):
            return 'ta'
        
        # Telugu detection
        if any(char in text for char in ['ా', 'ి', 'ీ', 'ు', 'ూ', 'ె', 'ే', 'ై', 'ొ', 'ో', 'ౌ']):
            return 'te'
        
        # Common English words check
        english_words = ['the', 'and', 'for', 'you', 'your', 'this', 'that', 'with', 'have', 'from']
        english_count = sum(1 for word in english_words if word in text_lower)
        
        if english_count > 2:
            return 'en'
        
        # Default to English
        return 'en'
    
    def translate_text(self, text, target_lang='en', source_lang=None):
        """Translate text using Google Translate API (requires internet)"""
        if target_lang == 'en' or (source_lang and source_lang == target_lang):
            return text
        
        if not REQUESTS_AVAILABLE:
            return text  # Return original if requests not available
        
        try:
            # Simple Google Translate API call
            url = "https://translate.googleapis.com/translate_a/single"
            
            params = {
                'client': 'gtx',
                'sl': source_lang or 'auto',
                'tl': target_lang,
                'dt': 't',
                'q': text
            }
            
            response = requests.get(url, params=params, timeout=5)
            
            if response.status_code == 200:
                data = response.json()
                if data and len(data) > 0 and len(data[0]) > 0:
                    translated_parts = [part[0] for part in data[0] if part[0]]
                    return ' '.join(translated_parts)
            
            return text  # Return original if translation fails
            
        except Exception as e:
            logger.debug(f"Translation failed: {e}")
            return text
    
    def get_financial_terms(self, language='en'):
        """Get financial terms in different languages"""
        terms = {
            'en': {
                'income': 'Income',
                'expense': 'Expense',
                'savings': 'Savings',
                'investment': 'Investment',
                'tax': 'Tax',
                'insurance': 'Insurance',
                'budget': 'Budget',
                'portfolio': 'Portfolio'
            },
            'hi': {
                'income': 'आय',
                'expense': 'व्यय',
                'savings': 'बचत',
                'investment': 'निवेश',
                'tax': 'कर',
                'insurance': 'बीमा',
                'budget': 'बजट',
                'portfolio': 'पोर्टफोलियो'
            },
            'ta': {
                'income': 'வருமானம்',
                'expense': 'செலவு',
                'savings': 'சேமிப்பு',
                'investment': 'முதலீடு',
                'tax': 'வரி',
                'insurance': 'காப்பீடு',
                'budget': 'பட்ஜெட்',
                'portfolio': 'போர்ட்ஃபோலியோ'
            }
        }
        
        return terms.get(language, terms['en'])

# Initialize multilingual support
multilingual = MultilingualSupport()

# ====== STREAMLIT UI COMPONENTS ======
def setup_streamlit_page():
    """Setup Streamlit page configuration"""
    if not STREAMLIT_AVAILABLE:
        return
    
    try:
        st.set_page_config(
            page_title=f"{CONFIG.APP_NAME} v{CONFIG.APP_VERSION}",
            page_icon="💰",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        # Custom CSS
        st.markdown("""
        <style>
        .main-header {
            font-size: 2.5rem;
            color: #2563eb;
            text-align: center;
            margin-bottom: 1rem;
        }
        .sub-header {
            font-size: 1.2rem;
            color: #6b7280;
            text-align: center;
            margin-bottom: 2rem;
        }
        .feature-card {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 1.5rem;
            border-radius: 10px;
            margin: 1rem 0;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }
        .success-box {
            background-color: #d1fae5;
            border-left: 4px solid #10b981;
            padding: 1rem;
            margin: 1rem 0;
            border-radius: 4px;
        }
        .warning-box {
            background-color: #fef3c7;
            border-left: 4px solid #f59e0b;
            padding: 1rem;
            margin: 1rem 0;
            border-radius: 4px;
        }
        .info-box {
            background-color: #dbeafe;
            border-left: 4px solid #3b82f6;
            padding: 1rem;
            margin: 1rem 0;
            border-radius: 4px;
        }
        </style>
        """, unsafe_allow_html=True)
        
    except Exception as e:
        logger.error(f"Streamlit setup failed: {e}")

def show_login_page():
    """Show login/registration page"""
    if not STREAMLIT_AVAILABLE:
        return
    
    st.title(f"🔐 {CONFIG.APP_NAME}")
    st.markdown(f"### Version {CONFIG.APP_VERSION}")
    
    tab1, tab2 = st.tabs(["Login", "Register"])
    
    with tab1:
        with st.form("login_form"):
            username = st.text_input("Username or Email")
            password = st.text_input("Password", type="password")
            submit = st.form_submit_button("Login", use_container_width=True)
            
            if submit:
                if username and password:
                    success, message = user_manager.login_user(username, password)
                    if success:
                        st.success("✅ Login successful!")
                        st.session_state.logged_in = True
                        st.session_state.user = user_manager.current_user
                        st.rerun()
                    else:
                        st.error(f"❌ {message}")
                else:
                    st.warning("Please enter both username and password")
    
    with tab2:
        with st.form("register_form"):
            col1, col2 = st.columns(2)
            with col1:
                username = st.text_input("Username*")
                email = st.text_input("Email*")
            with col2:
                full_name = st.text_input("Full Name")
                phone = st.text_input("Phone")
            
            col3, col4 = st.columns(2)
            with col3:
                password = st.text_input("Password*", type="password")
            with col4:
                confirm_password = st.text_input("Confirm Password*", type="password")
            
            submit = st.form_submit_button("Register", use_container_width=True)
            
            if submit:
                if not username or not email or not password:
                    st.error("Please fill all required fields (*)")
                elif password != confirm_password:
                    st.error("Passwords do not match")
                elif len(password) < CONFIG.PASSWORD_MIN_LENGTH:
                    st.error(f"Password must be at least {CONFIG.PASSWORD_MIN_LENGTH} characters")
                else:
                    success, message = user_manager.register_user(
                        username, email, password, full_name, phone
                    )
                    if success:
                        st.success("✅ Registration successful! Please login.")
                    else:
                        st.error(f"❌ {message}")

def show_dashboard():
    """Show main dashboard"""
    if not STREAMLIT_AVAILABLE:
        return
    
    user = st.session_state.get('user', {})
    
    # Header
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        st.markdown(f"# 👋 Welcome, {user.get('username', 'User')}!")
        st.markdown(f"### {CONFIG.APP_NAME} - Your AI Financial Assistant")
    
    with col2:
        if st.button("🔄 Refresh Data", use_container_width=True):
            st.rerun()
    
    with col3:
        if st.button("🚪 Logout", use_container_width=True):
            user_manager.logout_user()
            st.session_state.logged_in = False
            st.session_state.user = None
            st.rerun()
    
    st.divider()
    
    # Quick Stats
    st.subheader("📊 Quick Financial Snapshot")
    
    # Get financial summary
    if user:
        summary = user_manager.get_financial_summary(user['id'], 30)
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Monthly Income", f"₹{summary.get('income', 0):,.0f}")
        with col2:
            st.metric("Monthly Expenses", f"₹{summary.get('expenses', 0):,.0f}")
        with col3:
            st.metric("Monthly Savings", f"₹{summary.get('savings', 0):,.0f}")
        with col4:
            st.metric("Savings Rate", f"{summary.get('savings_rate', 0):.1f}%")
    
    # Market Overview
    st.subheader("📈 Market Overview")
    
    try:
        market_data = financial_data.get_market_summary()
        
        if market_data.get('nifty50'):
            nifty = market_data['nifty50']
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric(
                    "Nifty 50",
                    f"₹{nifty.get('price', 0):,.0f}",
                    f"{nifty.get('change_percent', 0):+.2f}%"
                )
            
            if market_data.get('sensex'):
                sensex = market_data['sensex']
                with col2:
                    st.metric(
                        "Sensex",
                        f"₹{sensex.get('price', 0):,.0f}",
                        f"{sensex.get('change_percent', 0):+.2f}%"
                    )
            
            with col3:
                st.metric("Last Updated", market_data.get('last_updated', '').split('T')[0])
    except:
        st.info("Market data unavailable. Install yfinance for real-time data.")
    
    # AI Agents Grid
    st.subheader("🤖 AI Agents")
    
    agents = agent_manager.list_agents()
    cols = st.columns(3)
    
    for i, agent in enumerate(agents):
        with cols[i % 3]:
            with st.container():
                st.markdown(f"**{agent['name']}**")
                st.caption(agent['description'])
                
                if st.button(f"Use {agent['name']}", key=f"agent_{i}", use_container_width=True):
                    st.session_state.current_agent = agent['name'].lower().replace(' ', '_')
                    st.rerun()
    
    # Quick Actions
    st.subheader("⚡ Quick Actions")
    
    actions = st.columns(5)
    action_buttons = [
        ("💬 AI Chat", "ai_chat"),
        ("📈 Stock Analysis", "stock_analysis"),
        ("🧾 Tax Calculator", "tax_calculator"),
        ("🏥 Insurance Analyzer", "insurance_analyzer"),
        ("🛡️ Scam Check", "scam_check")
    ]
    
    for i, (label, page) in enumerate(action_buttons):
        with actions[i]:
            if st.button(label, use_container_width=True):
                st.session_state.current_page = page
                st.rerun()

def show_ai_chat():
    """Show AI chat interface"""
    if not STREAMLIT_AVAILABLE:
        return
    
    st.title("💬 AI Financial Assistant")
    
    # Initialize chat history
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    
    # Display chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Chat input
    if prompt := st.chat_input("Ask me anything about finance..."):
        # Add user message
        st.session_state.chat_history.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Get AI response
        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response = ollama_manager.generate(prompt, task_type="financial_advice")
                st.markdown(response)
                st.session_state.chat_history.append({"role": "assistant", "content": response})
    
    # Chat controls
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Clear Chat", use_container_width=True):
            st.session_state.chat_history = []
            st.rerun()
    
    with col2:
        if st.button("Export Chat", use_container_width=True):
            chat_text = "\n\n".join([f"{m['role'].upper()}: {m['content']}" 
                                    for m in st.session_state.chat_history])
            st.download_button(
                label="Download Chat",
                data=chat_text,
                file_name=f"finprox_chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain"
            )

def show_stock_analysis():
    """Show stock analysis interface"""
    if not STREAMLIT_AVAILABLE:
        return
    
    st.title("📈 Stock Analysis & Predictions")
    
    tab1, tab2, tab3 = st.tabs(["Stock Analysis", "Watchlist", "Market Insights"])
    
    with tab1:
        st.subheader("Analyze Any Stock")
        
        # Stock input
        symbol = st.text_input("Enter Stock Symbol (e.g., RELIANCE.NS, TCS.NS, AAPL)", 
                              value="RELIANCE.NS").upper()
        
        col1, col2 = st.columns(2)
        with col1:
            period = st.selectbox("Time Period", ["1d", "5d", "1mo", "3mo", "6mo", "1y", "2y"], index=5)
        with col2:
            if st.button("Analyze Stock", use_container_width=True):
                st.session_state.analyze_symbol = symbol
        
        if st.session_state.get('analyze_symbol') == symbol:
            with st.spinner(f"Fetching data for {symbol}..."):
                # Get stock data
                stock_data = financial_data.get_stock_data(symbol, period)
                
                if stock_data:
                    # Display basic info
                    st.subheader(f"{stock_data.get('company_name', symbol)} ({symbol})")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric(
                            "Current Price",
                            f"₹{stock_data.get('current_price', 0):,.2f}",
                            f"{stock_data.get('change_percent', 0):+.2f}%"
                        )
                    with col2:
                        st.metric("Market Cap", f"₹{stock_data.get('market_cap', 0):,.0f}")
                    with col3:
                        st.metric("P/E Ratio", f"{stock_data.get('pe_ratio', 0):.2f}")
                    with col4:
                        st.metric("52W Range", 
                                 f"₹{stock_data.get('52_week_low', 0):,.0f}-₹{stock_data.get('52_week_high', 0):,.0f}")
                    
                    # AI Analysis
                    st.subheader("🤖 AI Analysis")
                    
                    with st.spinner("Generating AI insights..."):
                        analysis = agent_manager.execute_agent(
                            'stock_analyst',
                            'analyze_stock',
                            {'symbol': symbol, 'period': period}
                        )
                        
                        if isinstance(analysis, dict):
                            st.json(analysis)
                        else:
                            st.markdown(analysis)
                    
                    # Add to watchlist
                    if user_manager.current_user:
                        if st.button("Add to Watchlist", use_container_width=True):
                            try:
                                query = '''
                                    INSERT OR IGNORE INTO stock_watchlist (user_id, symbol, notes)
                                    VALUES (?, ?, ?)
                                '''
                                db.execute_query(query, (
                                    user_manager.current_user['id'],
                                    symbol,
                                    f"Added {datetime.now().strftime('%Y-%m-%d')}"
                                ))
                                st.success(f"✅ {symbol} added to watchlist")
                            except:
                                st.error("Failed to add to watchlist")
                else:
                    st.error(f"Could not fetch data for {symbol}. Please check the symbol.")
    
    with tab2:
        st.subheader("Your Watchlist")
        
        if user_manager.current_user:
            try:
                query = '''
                    SELECT symbol, added_date, notes 
                    FROM stock_watchlist 
                    WHERE user_id = ?
                    ORDER BY added_date DESC
                '''
                watchlist = db.execute_query(query, (user_manager.current_user['id'],), fetch_all=True)
                
                if watchlist:
                    for item in watchlist:
                        with st.expander(f"📊 {item['symbol']}"):
                            # Get current data
                            stock_data = financial_data.get_stock_data(item['symbol'], "1d")
                            if stock_data:
                                col1, col2 = st.columns(2)
                                with col1:
                                    st.metric("Price", f"₹{stock_data.get('current_price', 0):,.2f}")
                                with col2:
                                    st.metric("Change", f"{stock_data.get('change_percent', 0):+.2f}%")
                            
                            if st.button("Analyze", key=f"analyze_{item['symbol']}"):
                                st.session_state.analyze_symbol = item['symbol']
                                st.rerun()
                            
                            if st.button("Remove", key=f"remove_{item['symbol']}"):
                                delete_query = "DELETE FROM stock_watchlist WHERE user_id = ? AND symbol = ?"
                                db.execute_query(delete_query, (user_manager.current_user['id'], item['symbol']))
                                st.rerun()
                else:
                    st.info("Your watchlist is empty. Add stocks from the analysis tab.")
            except:
                st.error("Error loading watchlist")
        else:
            st.info("Please login to use watchlist feature")
    
    with tab3:
        st.subheader("Market Insights")
        
        if st.button("Generate Market Insights", use_container_width=True):
            with st.spinner("Analyzing market trends..."):
                # Get market data
                market_data = financial_data.get_market_summary()
                
                prompt = f"""
                Current Market Data:
                {json.dumps(market_data, indent=2)}
                
                Provide market insights covering:
                1. Overall market sentiment
                2. Sector performance trends
                3. Key economic indicators to watch
                4. Investment opportunities
                5. Risk factors and warnings
                
                Focus on Indian markets and provide actionable insights.
                """
                
                insights = ollama_manager.generate(prompt, task_type="market_analysis")
                st.markdown(insights)

def show_tax_calculator():
    """Show tax calculator for India"""
    if not STREAMLIT_AVAILABLE:
        return
    
    st.title("🧾 Indian Tax Calculator")
    
    st.markdown("""
    <div class="info-box">
    <b>Note:</b> This calculator provides estimates based on standard tax slabs. 
    For accurate filing, consult a tax professional or use official IT portal.
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Income Details")
        
        income = st.number_input("Gross Annual Income (₹)", 
                                min_value=0.0, 
                                value=1000000.0, 
                                step=10000.0)
        
        regime = st.radio("Tax Regime", 
                         ["new_regime", "old_regime"],
                         format_func=lambda x: "New Regime" if x == "new_regime" else "Old Regime")
    
    with col2:
        st.subheader("Deductions")
        
        # Common deductions for India
        section_80c = st.number_input("Section 80C (PPF, ELSS, LIC, etc.)", 
                                     min_value=0.0, 
                                     max_value=150000.0, 
                                     value=150000.0,
                                     step=10000.0)
        
        section_80d = st.number_input("Section 80D (Health Insurance)", 
                                     min_value=0.0, 
                                     max_value=75000.0, 
                                     value=25000.0,
                                     step=5000.0)
        
        hra = st.number_input("HRA Exemption", 
                             min_value=0.0, 
                             value=0.0,
                             step=10000.0)
        
        other_deductions = st.number_input("Other Deductions", 
                                          min_value=0.0, 
                                          value=0.0,
                                          step=10000.0)
    
    total_deductions = section_80c + section_80d + hra + other_deductions
    
    if st.button("Calculate Tax", use_container_width=True):
        with st.spinner("Calculating tax and generating insights..."):
            # Calculate tax
            tax_result = agent_manager.execute_agent(
                'tax_optimizer',
                'calculate_tax',
                {
                    'income': income,
                    'deductions': total_deductions,
                    'regime': regime,
                    'additional_info': {
                        'section_80c': section_80c,
                        'section_80d': section_80d,
                        'hra': hra,
                        'other_deductions': other_deductions
                    }
                }
            )
            
            if isinstance(tax_result, dict):
                # Display results
                st.subheader("📊 Tax Calculation Results")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Gross Income", f"₹{tax_result['gross_income']:,.0f}")
                with col2:
                    st.metric("Total Deductions", f"₹{tax_result['deductions']:,.0f}")
                with col3:
                    st.metric("Taxable Income", f"₹{tax_result['taxable_income']:,.0f}")
                with col4:
                    st.metric("Total Tax", f"₹{tax_result['total_tax']:,.0f}")
                
                # Effective tax rate
                st.metric("Effective Tax Rate", f"{tax_result['effective_tax_rate']:.1f}%")
                
                # AI Insights
                st.subheader("💡 Tax Optimization Insights")
                if isinstance(tax_result['ai_insights'], str):
                    st.markdown(tax_result['ai_insights'])
                else:
                    st.write(tax_result['ai_insights'])
                
                # Comparison with other regime
                other_regime = "old_regime" if regime == "new_regime" else "new_regime"
                other_tax = agent_manager.execute_agent(
                    'tax_optimizer',
                    'calculate_tax',
                    {
                        'income': income,
                        'deductions': total_deductions,
                        'regime': other_regime
                    }
                )
                
                if isinstance(other_tax, dict):
                    st.subheader("🔄 Regime Comparison")
                    
                    comparison_data = {
                        'Current Regime': {
                            'Tax': tax_result['total_tax'],
                            'Effective Rate': tax_result['effective_tax_rate']
                        },
                        'Alternative Regime': {
                            'Tax': other_tax['total_tax'],
                            'Effective Rate': other_tax['effective_tax_rate']
                        }
                    }
                    
                    df = pd.DataFrame(comparison_data).T if PANDAS_AVAILABLE else None
                    if df is not None:
                        st.dataframe(df.style.format({
                            'Tax': '₹{:,.0f}',
                            'Effective Rate': '{:.1f}%'
                        }))
                    
                    savings = tax_result['total_tax'] - other_tax['total_tax']
                    if savings > 0:
                        st.success(f"💡 You could save ₹{savings:,.0f} by switching to the {other_regime.replace('_', ' ').title()}")
                    elif savings < 0:
                        st.info(f"📌 You're already in the better regime")
            else:
                st.error("Tax calculation failed")

def show_insurance_analyzer():
    """Show insurance policy analyzer"""
    if not STREAMLIT_AVAILABLE:
        return
    
    st.title("🏥 Insurance Policy Analyzer")
    
    tab1, tab2 = st.tabs(["Policy Analysis", "Policy Comparison"])
    
    with tab1:
        st.subheader("Analyze Insurance Policy")
        
        policy_type = st.selectbox("Policy Type", CONFIG.INSURANCE_TYPES)
        
        analysis_method = st.radio("Analysis Method", 
                                  ["Enter Policy Text", "Upload Document"],
                                  horizontal=True)
        
        policy_text = ""
        
        if analysis_method == "Enter Policy Text":
            policy_text = st.text_area("Paste Policy Text", 
                                      height=200,
                                      placeholder="Paste your insurance policy text here...",
                                      help="Paste the key sections of your policy including coverage, exclusions, and terms.")
        else:
            uploaded_file = st.file_uploader("Upload Policy Document", 
                                           type=['txt', 'pdf'],
                                           help="Upload text or PDF file (PDF requires additional libraries)")
            if uploaded_file:
                try:
                    # Simple text extraction
                    policy_text = uploaded_file.getvalue().decode('utf-8', errors='ignore')
                    st.success(f"✅ Extracted {len(policy_text)} characters")
                except:
                    st.error("Could not read file. Please use text file or paste text directly.")
        
        if st.button("Analyze Policy", use_container_width=True) and policy_text:
            with st.spinner("Analyzing policy..."):
                analysis = agent_manager.execute_agent(
                    'insurance_analyzer',
                    'analyze_policy',
                    {
                        'policy_text': policy_text,
                        'policy_type': policy_type,
                        'user_profile': st.session_state.get('user', {}).get('profile', {})
                    }
                )
                
                if isinstance(analysis, str):
                    st.markdown(analysis)
                else:
                    st.write(analysis)
    
    with tab2:
        st.subheader("Compare Policies")
        
        st.info("Enter details for up to 3 policies to compare")
        
        policies = []
        cols = st.columns(3)
        
        for i in range(3):
            with cols[i]:
                st.markdown(f"**Policy {i+1}**")
                
                policy_name = st.text_input(f"Policy Name {i+1}", key=f"name_{i}")
                premium = st.number_input(f"Annual Premium {i+1}", 
                                        min_value=0.0, 
                                        value=0.0,
                                        key=f"premium_{i}")
                coverage = st.number_input(f"Coverage Amount {i+1}", 
                                         min_value=0.0, 
                                         value=0.0,
                                         key=f"coverage_{i}")
                exclusions = st.text_area(f"Key Exclusions {i+1}", 
                                        height=100,
                                        key=f"exclusions_{i}")
                
                if policy_name and premium > 0:
                    policies.append({
                        'name': policy_name,
                        'premium': premium,
                        'coverage': coverage,
                        'exclusions': exclusions
                    })
        
        if policies and st.button("Compare Policies", use_container_width=True):
            with st.spinner("Comparing policies..."):
                comparison = agent_manager.execute_agent(
                    'insurance_analyzer',
                    'compare_policies',
                    {'policies': policies}
                )
                
                if isinstance(comparison, str):
                    st.markdown(comparison)
                else:
                    st.write(comparison)

def show_scam_check():
    """Show scam detection interface"""
    if not STREAMLIT_AVAILABLE:
        return
    
    st.title("🛡️ Scam & Fraud Detection")
    
    st.markdown("""
    <div class="warning-box">
    <b>Warning:</b> This tool helps identify potential scams but is not foolproof. 
    Always verify through official channels before taking any financial action.
    </div>
    """, unsafe_allow_html=True)
    
    tab1, tab2 = st.tabs(["Message Analysis", "Investment Scheme Check"])
    
    with tab1:
        st.subheader("Analyze Suspicious Message")
        
        message = st.text_area("Paste the suspicious message", 
                              height=150,
                              placeholder="Paste the message, email, or communication you received...")
        
        context = st.selectbox("Context", 
                              ["Investment Offer", "Lottery/Winning", "Job Offer", 
                               "Loan Offer", "Cryptocurrency", "Other"])
        
        if st.button("Analyze for Scam", use_container_width=True) and message:
            with st.spinner("Analyzing message..."):
                result = agent_manager.execute_agent(
                    'scam_detector',
                    'analyze_message',
                    {
                        'message': message,
                        'context': context
                    }
                )
                
                if isinstance(result, str):
                    st.markdown(result)
                else:
                    st.write(result)
    
    with tab2:
        st.subheader("Check Investment Scheme")
        
        st.info("Enter details of the investment scheme to check for legitimacy")
        
        scheme_name = st.text_input("Scheme Name")
        returns_promised = st.text_input("Promised Returns (e.g., 20% monthly)")
        investment_amount = st.number_input("Minimum Investment", min_value=0.0, value=0.0)
        scheme_details = st.text_area("Scheme Details", 
                                     height=150,
                                     placeholder="Describe how the scheme works, who is offering it, etc.")
        
        if st.button("Check Scheme", use_container_width=True) and scheme_name:
            with st.spinner("Checking scheme..."):
                result = agent_manager.execute_agent(
                    'scam_detector',
                    'check_investment_scheme',
                    {
                        'scheme_details': {
                            'name': scheme_name,
                            'returns_promised': returns_promised,
                            'minimum_investment': investment_amount,
                            'details': scheme_details
                        }
                    }
                )
                
                if isinstance(result, str):
                    st.markdown(result)
                else:
                    st.write(result)
        
        # Common scam patterns
        with st.expander("⚠️ Common Scam Patterns in India"):
            st.markdown("""
            1. **Ponzi/Pyramid Schemes**: High returns for recruiting others
            2. **Matka/Satta**: Illegal betting disguised as investment
            3. **Real Estate Scams**: Fake projects, forged documents
            4. **Gold Coin Schemes**: Overpriced gold with guaranteed buyback
            5. **Chit Fund Frauds**: Unregistered chit funds vanishing with money
            6. **Forex Trading Scams**: Unauthorized forex trading platforms
            7. **Cryptocurrency Scams**: Fake exchanges, pump-and-dump schemes
            
            **Red Flags**:
            - Returns too good to be true (>2% monthly consistently)
            - Pressure to invest quickly
            - Lack of proper documentation
            - Not registered with SEBI/RBI
            - Complex explanation of how money is made
            """)

def show_retirement_planner():
    """Show retirement planning interface"""
    if not STREAMLIT_AVAILABLE:
        return
    
    st.title("🎯 Retirement Planner")
    
    st.markdown("""
    <div class="info-box">
    This calculator helps estimate your retirement corpus needs based on Indian context.
    All calculations are in today's rupees, adjusted for inflation.
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Personal Details")
        
        current_age = st.slider("Current Age", 20, 70, 30)
        retirement_age = st.slider("Planned Retirement Age", current_age + 1, 75, 60)
        life_expectancy = st.slider("Life Expectancy", retirement_age + 1, 100, 85)
    
    with col2:
        st.subheader("Financial Details")
        
        current_expenses = st.number_input("Current Monthly Expenses (₹)", 
                                          min_value=1000.0, 
                                          value=50000.0, 
                                          step=5000.0)
        
        inflation_rate = st.slider("Expected Inflation Rate (%)", 3.0, 10.0, 6.0, 0.5)
        post_retirement_returns = st.slider("Post-Retirement Returns (%)", 3.0, 12.0, 7.0, 0.5)
    
    if st.button("Calculate Retirement Corpus", use_container_width=True):
        with st.spinner("Calculating retirement needs..."):
            result = agent_manager.execute_agent(
                'retirement_planner',
                'calculate_corpus',
                {
                    'current_age': current_age,
                    'retirement_age': retirement_age,
                    'current_expenses': current_expenses,
                    'inflation_rate': inflation_rate,
                    'post_retirement_returns': post_retirement_returns,
                    'life_expectancy': life_expectancy
                }
            )
            
            if isinstance(result, dict) and 'error' not in result:
                # Display results
                st.subheader("📊 Retirement Planning Results")
                
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Years to Retirement", result['years_to_retirement'])
                with col2:
                    st.metric("Retirement Years", result['retirement_years'])
                with col3:
                    st.metric("Future Annual Expenses", f"₹{result['future_annual_expenses_at_retirement']:,.0f}")
                with col4:
                    st.metric("Required Corpus", f"₹{result['required_corpus']:,.0f}")
                
                # Monthly savings needed
                st.metric("Monthly Savings Needed", f"₹{result['monthly_saving_needed']:,.0f}")
                
                # AI Recommendations
                st.subheader("💡 Retirement Planning Recommendations")
                if isinstance(result['recommendations'], str):
                    st.markdown(result['recommendations'])
                else:
                    st.write(result['recommendations'])
                
                # Investment breakdown
                with st.expander("Suggested Investment Allocation"):
                    st.markdown("""
                    **For retirement planning in India:**
                    
                    **Equity (60-70% for young investors):**
                    - Nifty 50 Index Funds
                    - Flexi-cap Mutual Funds
                    - Sectoral funds (only if you understand risks)
                    
                    **Debt (20-30%):**
                    - PPF (Public Provident Fund)
                    - NPS (National Pension System)
                    - Senior Citizen Savings Scheme (post-retirement)
                    - Corporate/Government Bonds
                    
                    **Gold (5-10%):**
                    - Sovereign Gold Bonds (SGB)
                    - Gold ETFs
                    
                    **Real Estate (optional):**
                    - Own house (for living, not speculation)
                    - REITs for portfolio diversification
                    """)
            elif isinstance(result, dict) and 'error' in result:
                st.error(result['error'])
            else:
                st.error("Retirement calculation failed")

def show_budget_planner():
    """Show budget planning interface"""
    if not STREAMLIT_AVAILABLE:
        return
    
    st.title("📊 Budget Planner")
    
    tab1, tab2 = st.tabs(["Create Budget", "Analyze Spending"])
    
    with tab1:
        st.subheader("Create Personal Budget")
        
        income = st.number_input("Monthly Income (₹)", 
                                min_value=0.0, 
                                value=100000.0, 
                                step=10000.0)
        
        st.subheader("Current Monthly Expenses")
        
        col1, col2 = st.columns(2)
        
        with col1:
            rent = st.number_input("Rent/Mortgage", min_value=0.0, value=20000.0)
            groceries = st.number_input("Groceries/Food", min_value=0.0, value=15000.0)
            utilities = st.number_input("Utilities (Electricity, Water, Gas)", min_value=0.0, value=5000.0)
            transportation = st.number_input("Transportation", min_value=0.0, value=8000.0)
        
        with col2:
            healthcare = st.number_input("Healthcare/Insurance", min_value=0.0, value=5000.0)
            education = st.number_input("Education", min_value=0.0, value=0.0)
            entertainment = st.number_input("Entertainment/Dining", min_value=0.0, value=10000.0)
            other = st.number_input("Other Expenses", min_value=0.0, value=10000.0)
        
        expenses = {
            'Rent/Mortgage': rent,
            'Groceries/Food': groceries,
            'Utilities': utilities,
            'Transportation': transportation,
            'Healthcare/Insurance': healthcare,
            'Education': education,
            'Entertainment/Dining': entertainment,
            'Other': other
        }
        
        total_expenses = sum(expenses.values())
        
        st.metric("Total Monthly Expenses", f"₹{total_expenses:,.0f}")
        st.metric("Remaining after Expenses", f"₹{income - total_expenses:,.0f}")
        
        if st.button("Generate Budget Plan", use_container_width=True):
            with st.spinner("Creating budget plan..."):
                budget = agent_manager.execute_agent(
                    'budget_planner',
                    'create_budget',
                    {
                        'income': income,
                        'expenses': expenses,
                        'financial_goals': ["Emergency fund", "Retirement savings", "Vacation fund"]
                    }
                )
                
                if isinstance(budget, str):
                    st.markdown(budget)
                else:
                    st.write(budget)
    
    with tab2:
        st.subheader("Analyze Spending Patterns")
        
        st.info("Upload your expense data or enter manually")
        
        # Example expense data
        example_expenses = {
            'January': {'Food': 15000, 'Transport': 8000, 'Entertainment': 10000, 'Shopping': 12000},
            'February': {'Food': 14000, 'Transport': 7500, 'Entertainment': 8000, 'Shopping': 15000},
            'March': {'Food': 16000, 'Transport': 8200, 'Entertainment': 12000, 'Shopping': 11000}
        }
        
        expense_data = st.text_area("Enter Expense Data (JSON format)", 
                                   value=json.dumps(example_expenses, indent=2),
                                   height=200)
        
        try:
            expense_dict = json.loads(expense_data)
            
            if st.button("Analyze Spending", use_container_width=True):
                with st.spinner("Analyzing spending patterns..."):
                    analysis = agent_manager.execute_agent(
                        'budget_planner',
                        'analyze_spending',
                        {
                            'expense_data': expense_dict,
                            'period': 'monthly'
                        }
                    )
                    
                    if isinstance(analysis, str):
                        st.markdown(analysis)
                    else:
                        st.write(analysis)
                        
        except json.JSONDecodeError:
            st.error("Invalid JSON format. Please check your expense data.")

def show_user_profile():
    """Show user profile management"""
    if not STREAMLIT_AVAILABLE:
        return
    
    if not st.session_state.get('user'):
        st.warning("Please login to view profile")
        return
    
    user = st.session_state.user
    
    st.title("👤 User Profile")
    
    with st.form("profile_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            username = st.text_input("Username", value=user.get('username', ''), disabled=True)
            email = st.text_input("Email", value=user.get('email', ''), disabled=True)
            full_name = st.text_input("Full Name", value=user.get('full_name', ''))
        
        with col2:
            phone = st.text_input("Phone", value=user.get('phone', ''))
            age = st.number_input("Age", min_value=18, max_value=100, 
                                 value=user.get('profile', {}).get('age', 30))
            occupation = st.text_input("Occupation", 
                                      value=user.get('profile', {}).get('occupation', ''))
        
        st.subheader("Financial Profile")
        
        col3, col4 = st.columns(2)
        
        with col3:
            income = st.number_input("Annual Income (₹)", 
                                    min_value=0.0, 
                                    value=float(user.get('profile', {}).get('income', 0)))
            risk_tolerance = st.selectbox("Risk Tolerance", 
                                         ['low', 'medium', 'high'],
                                         index=['low', 'medium', 'high'].index(
                                             user.get('profile', {}).get('risk_tolerance', 'medium')
                                         ))
        
        with col4:
            currency = st.selectbox("Currency", 
                                   CONFIG.SUPPORTED_CURRENCIES,
                                   index=CONFIG.SUPPORTED_CURRENCIES.index(
                                       user.get('profile', {}).get('currency', 'INR')
                                   ))
            tax_regime = st.selectbox("Preferred Tax Regime", 
                                     ['new_regime', 'old_regime'],
                                     index=['new_regime', 'old_regime'].index(
                                         user.get('profile', {}).get('tax_regime', 'new_regime')
                                     ))
        
        investment_goals = st.text_area("Investment Goals", 
                                       value=user.get('profile', {}).get('investment_goals', ''))
        
        financial_knowledge = st.selectbox("Financial Knowledge Level", 
                                          ['beginner', 'intermediate', 'advanced'],
                                          index=['beginner', 'intermediate', 'advanced'].index(
                                              user.get('profile', {}).get('financial_knowledge', 'beginner')
                                          ))
        
        if st.form_submit_button("Update Profile", use_container_width=True):
            success, message = user_manager.update_profile(
                user['id'],
                age=age,
                income=income,
                occupation=occupation,
                risk_tolerance=risk_tolerance,
                investment_goals=investment_goals,
                financial_knowledge=financial_knowledge,
                currency=currency,
                tax_regime=tax_regime
            )
            
            if success:
                # Update session state
                st.session_state.user['profile'].update({
                    'age': age,
                    'income': income,
                    'occupation': occupation,
                    'risk_tolerance': risk_tolerance,
                    'investment_goals': investment_goals,
                    'financial_knowledge': financial_knowledge,
                    'currency': currency,
                    'tax_regime': tax_regime
                })
                
                st.success("✅ Profile updated successfully!")
                st.rerun()
            else:
                st.error(f"❌ {message}")

def show_currency_converter():
    """Show currency converter"""
    if not STREAMLIT_AVAILABLE:
        return
    
    st.title("💱 Currency Converter")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        amount = st.number_input("Amount", min_value=0.01, value=1000.0, step=100.0)
    
    with col2:
        from_currency = st.selectbox("From", CONFIG.SUPPORTED_CURRENCIES, index=0)
    
    with col3:
        to_currency = st.selectbox("To", CONFIG.SUPPORTED_CURRENCIES, index=1)
    
    if st.button("Convert", use_container_width=True):
        with st.spinner("Converting..."):
            result = financial_data.convert_currency(amount, from_currency, to_currency)
            
            if result:
                st.success(f"## 💱 Conversion Result")
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric(
                        f"{amount} {from_currency}",
                        f"{result['converted']:,.2f} {to_currency}"
                    )
                with col2:
                    st.metric(
                        "Exchange Rate",
                        f"1 {from_currency} = {result['rate']:.4f} {to_currency}"
                    )
                with col3:
                    st.metric("Source", result['source'])
                
                if result.get('note'):
                    st.info(result['note'])
                
                # Historical trend analysis
                with st.expander("💡 Currency Insights"):
                    prompt = f"""
                    Provide insights for currency conversion from {from_currency} to {to_currency}:
                    
                    Current Rate: 1 {from_currency} = {result['rate']:.4f} {to_currency}
                    Amount: {amount} {from_currency} = {result['converted']:.2f} {to_currency}
                    
                    Provide:
                    1. Historical context (last year trend)
                    2. Economic factors affecting these currencies
                    3. Best time to convert (seasonal patterns if any)
                    4. Risks and considerations
                    
                    Focus on practical advice for Indian users.
                    """
                    
                    insights = ollama_manager.generate(prompt, task_type="currency_analysis")
                    st.markdown(insights)

# ====== MAIN APPLICATION ======
def main():
    """Main application entry point"""
    
    if STREAMLIT_AVAILABLE:
        # Setup Streamlit
        setup_streamlit_page()
        
        # Check if user is logged in
        if not st.session_state.get('logged_in'):
            show_login_page()
            return
        
        # Navigation sidebar
        with st.sidebar:
            st.markdown(f"## {CONFIG.APP_NAME}")
            st.caption(f"v{CONFIG.APP_VERSION}")
            
            # User info
            user = st.session_state.get('user', {})
            if user:
                st.markdown(f"**👤 {user.get('username', 'User')}**")
                st.caption(user.get('email', ''))
                st.divider()
            
            # Navigation
            pages = {
                "🏠 Dashboard": "dashboard",
                "💬 AI Chat": "ai_chat",
                "📈 Stock Analysis": "stock_analysis",
                "🧾 Tax Calculator": "tax_calculator",
                "🏥 Insurance Analyzer": "insurance_analyzer",
                "🛡️ Scam Check": "scam_check",
                "🎯 Retirement Planner": "retirement_planner",
                "📊 Budget Planner": "budget_planner",
                "👤 User Profile": "user_profile",
                "💱 Currency Converter": "currency_converter"
            }
            
            selected_page = st.session_state.get('current_page', 'dashboard')
            
            for label, page in pages.items():
                if st.sidebar.button(label, 
                                    use_container_width=True, 
                                    type="primary" if selected_page == page else "secondary"):
                    st.session_state.current_page = page
                    st.rerun()
            
            st.divider()
            
            # System status
            st.markdown("### 🖥️ System Status")
            
            ollama_status = "✅ Connected" if ollama_manager.active_model else "❌ Offline"
            st.caption(f"Ollama: {ollama_status}")
            st.caption(f"Model: {ollama_manager.active_model}")
            
            if st.sidebar.button("🔄 Refresh Status", use_container_width=True):
                ollama_manager._discover_models()
                st.rerun()
        
        # Show current page
        current_page = st.session_state.get('current_page', 'dashboard')
        
        if current_page == 'dashboard':
            show_dashboard()
        elif current_page == 'ai_chat':
            show_ai_chat()
        elif current_page == 'stock_analysis':
            show_stock_analysis()
        elif current_page == 'tax_calculator':
            show_tax_calculator()
        elif current_page == 'insurance_analyzer':
            show_insurance_analyzer()
        elif current_page == 'scam_check':
            show_scam_check()
        elif current_page == 'retirement_planner':
            show_retirement_planner()
        elif current_page == 'budget_planner':
            show_budget_planner()
        elif current_page == 'user_profile':
            show_user_profile()
        elif current_page == 'currency_converter':
            show_currency_converter()
        else:
            show_dashboard()
        
        # Footer
        st.divider()
        st.caption(f"© 2024 {CONFIG.APP_NAME} v{CONFIG.APP_VERSION} | All data stored locally | Privacy guaranteed")
        
    else:
        # Console interface if Streamlit not available
        print(f"\n{'='*60}")
        print(f" {CONFIG.APP_NAME} v{CONFIG.APP_VERSION}")
        print(f"{'='*60}")
        print("\n⚠️  Streamlit not installed. Running in console mode.")
        print("\nAvailable features via API:")
        print("1. AI Chat Assistant")
        print("2. Stock Analysis")
        print("3. Tax Calculator")
        print("4. Insurance Analysis")
        print("5. Scam Detection")
        print("6. Retirement Planning")
        print("7. Budget Planning")
        print("\nTo use web interface: pip install streamlit")
        print("Then run: streamlit run this_file.py")
        print("\nExiting...")

# ====== RUN APPLICATION ======
if __name__ == "__main__":
    try:
        logger.info("=" * 60)
        logger.info(f"🚀 Starting {CONFIG.APP_NAME} v{CONFIG.APP_VERSION}")
        logger.info(f"📁 Database: {CONFIG.DB_PATH}")
        logger.info(f"🤖 Default AI Model: {CONFIG.DEFAULT_OLLAMA_MODEL}")
        logger.info("=" * 60)
        
        # Validate configuration
        if not CONFIG.validate():
            logger.warning("Configuration validation failed. Using defaults.")
        
        # Initialize session state for Streamlit
        if STREAMLIT_AVAILABLE:
            if 'logged_in' not in st.session_state:
                st.session_state.logged_in = False
            if 'current_page' not in st.session_state:
                st.session_state.current_page = 'dashboard'
        
        # Run main application
        main()
        
        logger.info("✅ Application started successfully")
        
    except KeyboardInterrupt:
        logger.info("👋 Application interrupted by user")
        
    except Exception as e:
        logger.critical(f"❌ Application failed to start: {e}", exc_info=True)
        
        if STREAMLIT_AVAILABLE:
            st.error(f"Application error: {str(e)}")
        else:
            print(f"\n❌ Error: {str(e)}")
            print("\nTraceback:")
            traceback.print_exc()
    
    finally:
        # Cleanup
        try:
            db.close()
            logger.info("📁 Database connection closed")
        except:
            pass
        
        logger.info("👋 Application shutdown complete")
