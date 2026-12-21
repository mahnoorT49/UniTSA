'''
@Author: WANG Maonan
@Date: 2023-09-01 13:45:26
@Description: Generate 1-hour route files for the intersection scenario
@LastEditTime: 2024-03-24 18:51:07
'''
import random
from loguru import logger
from tshub.utils.init_log import set_logger
from tshub.utils.get_abs_path import get_abs_path
from tshub.sumo_tools.generate_routes import generate_route

SIM_MINUTES = 60
NUM_ROUTE_FILES = 5
TOTAL_FLOW_PER_MIN = 18
THROUGH_TURN_PROB = 0.9
EGO_PROB = 0.1
BACKGROUND_PROB = 0.9
BACKGROUND_SPEED = 15

# Initialize logger
current_file_path = get_abs_path(__file__)
set_logger(current_file_path('./'))

# Step 1: Define candidate per-minute flow pairs
elements = [
    [2, 16],
    [3, 15],
    [4, 14]
]

# Path to the SUMO network file
sumo_net = current_file_path("./env/4phases.net.xml")

for i in range(NUM_ROUTE_FILES):
    # Step 2: Randomly choose one of the flow pairs
    chosen_element = random.choice(elements)

    # Step 3: Generate a 60-minute list of flows from the chosen pair
    result_list = [random.choice(chosen_element) for _ in range(SIM_MINUTES)]
    logger.info(f'Chosen flow sequence: {result_list}.')

    generate_route(
        sumo_net=sumo_net,
        interval=[1] * SIM_MINUTES,  # Simulation duration: 60 minutes
        edge_flow_per_minute={
            'E0': result_list,
            '-E1': result_list,
            '-E2': [TOTAL_FLOW_PER_MIN - j for j in result_list],
            '-E3': [TOTAL_FLOW_PER_MIN - j for j in result_list],
        },  # Vehicles per minute entering each edge
        edge_turndef={
            'E0__E1': [THROUGH_TURN_PROB] * SIM_MINUTES,
            '-E1__-E0': [THROUGH_TURN_PROB] * SIM_MINUTES,
            '-E3__E2': [THROUGH_TURN_PROB] * SIM_MINUTES,
            '-E2__E3': [THROUGH_TURN_PROB] * SIM_MINUTES,
        },
        veh_type={
            'ego': {'color': '26, 188, 156', 'probability': EGO_PROB},
            'background': {'color': '155, 89, 182', 'speed': BACKGROUND_SPEED, 'probability': BACKGROUND_PROB},
        },
        output_trip=current_file_path('./testflow.trip.xml'),
        output_turndef=current_file_path('./testflow.turndefs.xml'),
        output_route=current_file_path(f'./routes/{i}.rou.xml'),
        interpolate_flow=False,
        interpolate_turndef=False,
    )
