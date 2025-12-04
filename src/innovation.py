class InnovationTracker:
    def __init__(self):
        self.innovation_number = 0  # Global innovation number tracker
        self.node_id = 0         # Global node ID tracker
        self.innovations = {}  # connection to innovation number mapping
        pass

    def next(self):
        """Get the next innovation number and increment the counter."""
        return self.innovation_number
    
    def next_node_id(self):
        """Get the next node ID and increment the counter."""
        id = self.node_id
        self.node_id += 1
        return id
    
    def update(self):
        """Increment the global innovation number."""
        self.innovation_number += 1
        pass

    def get_history(self):
        """Return the current innovation history."""
        return self.innovations.values()

    def get(self, key):
        """Get or assign an innovation number for a given structural change."""
        if key not in self.innovations:
            return -1
        return self.innovations[key]
    
    def track(self, key, value=None):
        """Assign a new innovation number for a given structural change."""
        if key not in self.innovations:
            self.innovations[key] = value
        