import os
import json
import random
import argparse
import logging
from typing import List, Dict, Any, Tuple

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class FencingDataGenerator:
    """
    Programmatic synthetic data generator for Olympic Fencing commentary.
    Generates varied sequences across Foil, Epee, and Sabre with complex officiating logic.
    """
    
    WEAPONS = ["Foil", "Epee", "Sabre"]
    FENCERS = ["Left", "Right"]
    ACTIONS = {
        "Foil": ["attack", "fleche", "lunge", "disengage", "beat-attack", "parry-riposte", "remise", "stop-hit", "march"],
        "Epee": ["lunge", "fleche", "counter-attack", "bind", "remise", "double-touch", "parry-riposte"],
        "Sabre": ["attack", "fleche", "cut", "parry-riposte", "attack-in-preparation", "simultaneous-attack", "march"]
    }
    TARGETS = {
        "Foil": ["torso", "back", "shoulder"],
        "Epee": ["toe", "hand", "thigh", "mask", "chest", "arm"],
        "Sabre": ["mask", "flank", "arm", "head"]
    }
    
    def __init__(self, seed: int = 42):
        random.seed(seed)

    def _generate_foil_bout(self) -> Tuple[str, Dict[str, Any]]:
        initiator = random.choice(self.FENCERS)
        other = "Right" if initiator == "Left" else "Left"
        action = random.choice(self.ACTIONS["Foil"])
        target = random.choice(self.TARGETS["Foil"])
        
        scenario = random.random()
        if scenario < 0.4: # Clean attack
            commentary = f"Foil Bout: {initiator} fencer initiates a rapid {action} landing a valid touch on the {target}. Point to {initiator}."
            analytics = {
                "weapon_type": "Foil",
                "initiator": initiator.lower(),
                "action_sequence": [action],
                "right_of_way_awarded": True,
                "hit_status": "valid",
                "final_point_recipient": initiator.lower()
            }
        elif scenario < 0.7: # Parry Riposte
            commentary = f"Foil Bout: {initiator} attacks with a {action}, but {other} fencer executes a crisp parry-riposte to the {target}. Referee awards point to {other}."
            analytics = {
                "weapon_type": "Foil",
                "initiator": initiator.lower(),
                "action_sequence": [action, "parry", "riposte"],
                "right_of_way_awarded": True,
                "hit_status": "valid",
                "final_point_recipient": other.lower()
            }
        else: # Off target
            commentary = f"Foil Bout: {initiator} fencer lunges for the {target} but hits off-target. White light on {initiator}'s side. No point."
            analytics = {
                "weapon_type": "Foil",
                "initiator": initiator.lower(),
                "action_sequence": ["lunge"],
                "right_of_way_awarded": False,
                "hit_status": "invalid",
                "final_point_recipient": "none"
            }
        return commentary, analytics

    def _generate_epee_bout(self) -> Tuple[str, Dict[str, Any]]:
        initiator = random.choice(self.FENCERS)
        other = "Right" if initiator == "Left" else "Left"
        action = random.choice(self.ACTIONS["Epee"])
        target = random.choice(self.TARGETS["Epee"])
        
        scenario = random.random()
        if scenario < 0.4: # Single touch
            commentary = f"Epee Bout: {initiator} fencer catches the {other}'s {target} with a precise {action}. Single light registered."
            analytics = {
                "weapon_type": "Epee",
                "initiator": initiator.lower(),
                "action_sequence": [action],
                "right_of_way_awarded": False,
                "hit_status": "valid",
                "final_point_recipient": initiator.lower()
            }
        elif scenario < 0.7: # Double touch
            commentary = f"Epee Bout: Both fencers lunge simultaneously. Double touch on the {target}. Point for both."
            analytics = {
                "weapon_type": "Epee",
                "initiator": "both",
                "action_sequence": ["lunge"],
                "right_of_way_awarded": False,
                "hit_status": "valid",
                "final_point_recipient": "both"
            }
        else: # Passive / Non-combativity
            commentary = "Epee Bout: One minute of inactivity. Referee calls P-yellow card for both fencers due to non-combativity."
            analytics = {
                "weapon_type": "Epee",
                "initiator": "none",
                "action_sequence": ["non-combativity"],
                "right_of_way_awarded": False,
                "hit_status": "invalid",
                "final_point_recipient": "none"
            }
        return commentary, analytics

    def _generate_sabre_bout(self) -> Tuple[str, Dict[str, Any]]:
        initiator = random.choice(self.FENCERS)
        other = "Right" if initiator == "Left" else "Left"
        action = random.choice(self.ACTIONS["Sabre"])
        
        scenario = random.random()
        if scenario < 0.3: # Attack in preparation
            commentary = f"Sabre Bout: {initiator} fencer starts a march, but {other} hits with an attack-in-preparation. Point {other}."
            analytics = {
                "weapon_type": "Sabre",
                "initiator": initiator.lower(),
                "action_sequence": ["march", "attack-in-preparation"],
                "right_of_way_awarded": True,
                "hit_status": "valid",
                "final_point_recipient": other.lower()
            }
        elif scenario < 0.6: # Simultaneous
            commentary = "Sabre Bout: Simultaneous action in the box. Both fencers accelerate and hit together. No point."
            analytics = {
                "weapon_type": "Sabre",
                "initiator": "both",
                "action_sequence": ["simultaneous"],
                "right_of_way_awarded": False,
                "hit_status": "invalid",
                "final_point_recipient": "none"
            }
        else: # Successful attack
            commentary = f"Sabre Bout: {initiator} takes the priority with a strong {action} to the mask. Touch and point {initiator}."
            analytics = {
                "weapon_type": "Sabre",
                "initiator": initiator.lower(),
                "action_sequence": [action],
                "right_of_way_awarded": True,
                "hit_status": "valid",
                "final_point_recipient": initiator.lower()
            }
        return commentary, analytics

    def generate_sample(self) -> Dict[str, Any]:
        weapon = random.choice(self.WEAPONS)
        if weapon == "Foil":
            commentary, analytics = self._generate_foil_bout()
        elif weapon == "Epee":
            commentary, analytics = self._generate_epee_bout()
        else:
            commentary, analytics = self._generate_sabre_bout()
            
        return {
            "commentary": commentary,
            "analytics_output": json.dumps(analytics)
        }

    def save_dataset(self, n_samples: int, output_path: str):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            for _ in range(n_samples):
                sample = self.generate_sample()
                f.write(json.dumps(sample) + "\n")
        logger.info(f"Saved {n_samples} samples to {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Synthetic Fencing Data Generator")
    parser.add_argument("--train_size", type=int, default=100000)
    parser.add_argument("--val_size", type=int, default=10000)
    parser.add_argument("--output_dir", type=str, default="data")
    
    args = parser.parse_args()
    generator = FencingDataGenerator()
    generator.save_dataset(args.train_size, os.path.join(args.output_dir, "train.jsonl"))
    generator.save_dataset(args.val_size, os.path.join(args.output_dir, "val.jsonl"))
