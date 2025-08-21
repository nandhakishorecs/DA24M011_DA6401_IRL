# Helper functions
def get_taxi_position(state, env):
    """Decode taxi position from state."""
    if not isinstance(state, int):
        raise ValueError(f"Expected state to be an integer, got {type(state)}: {state}")
    decoded = env.decode(state)
    return decoded[0], decoded[1]  # taxi_row, taxi_col

def execute_primitive_action(env, action, max_steps):
    """Execute a primitive action and return state, reward, done, truncated."""
    state, reward, done, truncated, _ = env.step(action)
    return state, reward, done, truncated

def move_to_location(env, start_state, goal_pos, max_steps):
    """Execute option to move taxi to a goal location."""
    state = start_state
    total_reward = 0
    steps = 0
    done = False
    truncated = False
    taxi_row, taxi_col = get_taxi_position(state, env)
    
    while (taxi_row, taxi_col) != goal_pos and steps < max_steps:
        if taxi_row < goal_pos[0]:
            action = 0  # south
        elif taxi_row > goal_pos[0]:
            action = 1  # north
        elif taxi_col < goal_pos[1]:
            action = 2  # east
        elif taxi_col > goal_pos[1]:
            action = 3  # west
        else:
            break
        state, reward, done, truncated = execute_primitive_action(env, action, max_steps)
        total_reward += reward
        taxi_row, taxi_col = get_taxi_position(state, env)
        steps += 1
        if done or truncated:
            break
    return state, total_reward, done or truncated, steps

def alt_move_to_passenger(env, start_state, max_steps, locations):
    """Option to move to passenger's location."""
    state = start_state
    total_reward = 0
    steps = 0
    done = False
    truncated = False
    if not isinstance(state, int):
        raise ValueError(f"Expected state to be an integer, got {type(state)}: {state}")
    
    decoded = env.decode(state)
    taxi_row, taxi_col = decoded[0], decoded[1]
    passenger_loc = decoded[2]
    
    if passenger_loc < 4:  # Passenger not in taxi
        goal_pos = locations[passenger_loc]
        while (taxi_row, taxi_col) != goal_pos and steps < max_steps:
            if taxi_row < goal_pos[0]:
                action = 0
            elif taxi_row > goal_pos[0]:
                action = 1
            elif taxi_col < goal_pos[1]:
                action = 2
            elif taxi_col > goal_pos[1]:
                action = 3
            else:
                break
            state, reward, done, truncated = execute_primitive_action(env, action, max_steps)
            total_reward += reward
            taxi_row, taxi_col = get_taxi_position(state, env)
            steps += 1
            if done or truncated:
                break
    return state, total_reward, done or truncated, steps

def alt_move_to_destination(env, start_state, max_steps, locations):
    """Option to move to destination."""
    state = start_state
    total_reward = 0
    steps = 0
    done = False
    truncated = False
    if not isinstance(state, int):
        raise ValueError(f"Expected state to be an integer, got {type(state)}: {state}")
    
    decoded = env.decode(state)
    taxi_row, taxi_col = decoded[0], decoded[1]
    dest_loc = decoded[3]
    
    goal_pos = locations[dest_loc]
    while (taxi_row, taxi_col) != goal_pos and steps < max_steps:
        if taxi_row < goal_pos[0]:
            action = 0
        elif taxi_row > goal_pos[0]:
            action = 1
        elif taxi_col < goal_pos[1]:
            action = 2
        elif taxi_col > goal_pos[1]:
            action = 3
        else:
            break
        state, reward, done, truncated = execute_primitive_action(env, action, max_steps)
        total_reward += reward
        taxi_row, taxi_col = get_taxi_position(state, env)
        steps += 1
        if done or truncated:
            break
    return state, total_reward, done or truncated, steps