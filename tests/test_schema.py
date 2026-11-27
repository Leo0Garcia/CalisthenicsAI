from calisthenicsai.data.schema import COCO17, EDGES, JOINTS, KEYPOINT_COLUMNS, joint_index


def test_joint_and_column_counts():
    assert len(JOINTS) == 25
    assert len(set(JOINTS)) == 25
    assert len(KEYPOINT_COLUMNS) == 75


def test_columns_are_grouped_per_joint():
    assert KEYPOINT_COLUMNS[:3] == ["NoseX", "NoseY", "NoseC"]
    assert KEYPOINT_COLUMNS[-3:] == ["RHeelX", "RHeelY", "RHeelC"]


def test_coco_subset_is_the_first_17_joints():
    assert COCO17[0] == "Nose"
    assert COCO17[-1] == "RAnkle"
    assert joint_index("RAnkle") == 16


def test_edges_only_use_known_joints():
    for a, b in EDGES:
        assert a in JOINTS and b in JOINTS
