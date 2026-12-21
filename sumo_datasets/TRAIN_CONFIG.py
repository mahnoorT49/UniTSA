'''
@Author: WANG Maonan
@Date: 2023-02-15 14:33:49
@Description: Road networks used for training
@LastEditTime: 2024-03-24 19:00:58
'''
TRAIN_SUMO_CONFIG = dict(
    # Four-way intersection, lane counts (3, 3, 3, 3)
    train_four_3=dict(
        tls_id = 'J1',
        sumocfg = 'train_four_3.sumocfg',  # Associated SUMO config file
        nets = ['2phases.net.xml', '4phases.net.xml', '4phases_s.net.xml'],
        routes = ['0.rou.xml', '1.rou.xml', '2.rou.xml', '3.rou.xml', '4.rou.xml'],
        start_time = 0,  # Route start time (seconds)
        edges = ['E0', '-E2', '-E1', '-E3'],  # Incoming edge IDs
        connections = {
            'WE-EW':['E0 E1', '-E1 -E0'],
            'NS-SN':['-E3 E2', '-E2 E3']
        }
    ),
    # Four-way intersection, lane counts (3, 4, 5, 5)
    train_four_345=dict(
        tls_id = 'J1',
        sumocfg = 'train_four_345.sumocfg',
        nets = ['4phases.net.xml', '4phases_s.net.xml', '6phases.net.xml'],
        routes = ['0.rou.xml', '1.rou.xml', '2.rou.xml', '3.rou.xml', '4.rou.xml'],
        start_time = 0,
        edges = ['E0', '-E2', '-E1', '-E3'],
        connections = {
            'WE-EW':['E0 E1', '-E1 -E0'],
            'NS-SN':['-E3 E2', '-E2 E3']
        }
    ),
    # Three-way intersection, lane counts (3, 3, 3)
    train_three_3=dict(
        tls_id = 'J1',
        sumocfg = 'train_three_3.sumocfg',
        nets = ['3phases.net.xml', '3phases_s.net.xml'],
        routes = ['0.rou.xml', '1.rou.xml', '2.rou.xml', '3.rou.xml', '4.rou.xml'],
        start_time = 0,
        edges = ['E0', '-E1', '-E3'],
        connections = {
            'WE-EW':['E0 E1', '-E1 -E0'],
        }
    ),
)
