class World:
    size: int
    actions: list[str]
    goal: int

    def navigate(self, state: int, action: int) -> int:
        raise NotImplementedError()


class Line(World):
    def __init__(self, length: int, goal: int):
        self.length = length
        self.size = length
        self.actions = ['l', 'r']
        self.goal = goal

    def navigate(self, state: int, action_idx: int) -> int:
        action = self.actions[action_idx]
        if action == 'l':
            return max(state - 1, 0)
        else:
            return min(state + 1, self.length - 1)


class Grid(World):
    def __init__(self, width: int, height: int, goal: int):
        self.width = width
        self.height = height
        self.size = width * height
        self.actions = ['l', 'r', 'u', 'd']
        self.goal = goal

    def navigate(self, state: int, action_idx: int) -> int:
        action = self.actions[action_idx]
        x = state % self.width
        y = state // self.width

        if action == 'l':
            if x != 0:
                return state - 1
        elif action == 'r':
            if x != self.width - 1:
                return state + 1
        elif action == 'u':
            if y != 0:
                return state - self.width
        else:
            if y != self.height - 1:
                return state + self.width
        return state


class Maze(World):
    def __init__(self, width: int, depth: int, goal: int):
        if width % 2 == 0:
            raise ValueError('Width must be odd for maze generation')

        self.width = width
        self.depth = depth
        self.size = width + 3 * (depth - 1)
        self.actions = ['l', 'r', 'u', 'd']
        self.goal = goal

    def navigate(self, state: int, action_index: int) -> int:
        action = self.actions[action_index]
        if action == 'l':
            if 0 < state < self.width:
                return state - 1
        elif action == 'r':
            if 0 <= state < self.width - 1:
                return state + 1
        elif action == 'u':
            if state == self.width:
                return 0
            elif state == self.width + 1:
                return (self.width - 1) // 2
            elif state >= self.width + 2:
                return state - 3
        else:
            if state == 0:
                return self.width
            elif state == (self.width - 1) // 2:
                return self.width + 1
            elif self.width - 1 <= state < self.size - 3:
                return state + 3
        return state
