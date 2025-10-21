import numpy as np

class SPEED():
    def __init__(self, params):
        """Initialise la classe Speed avec un modèle PyTorch."""
        self.position =  params
        self.past_position = params
        self.past_speed = 0
        self.speed = 0
        self.acceleration = 0
    
    def update_state(self, params):
        self.past_position = self.position
        self.position = params
        self.past_speed = self.speed
        self.speed = self.position - self.past_position
        self.acceleration = self.speed - self.past_speed    

    def get_speed(self):
        return self.speed
    def get_acceleration(self):
        return self.acceleration
    def get_position(self):
        return self.position
    def set_position(self, params):
        self.position = params
    
    def reset(self, params):
        self.position =  params
        self.past_position = params
        self.past_speed = 0
        self.speed = 0
        self.acceleration = 0
    
    def print_state(self):
        print("Position norm:", np.linalg.norm(self.position))
        print("Speed norm:", np.linalg.norm(self.speed))
        print("Acceleration norm:", np.linalg.norm(self.acceleration))
    
