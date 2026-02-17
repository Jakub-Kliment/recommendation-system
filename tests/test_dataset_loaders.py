import pytest
import tensorflow as tf
import os
import numpy as np
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data_pipeline.build_ranking_dataset import build_ranking_dataset_from_tfrecords, build_ranking_dataset
from data_pipeline.build_dataset import build_retrieval_dataset_from_tfrecords

def test_build_ranking_dataset_from_tfrecords(tmp_path):
    """Test ranking dataset loader with a dummy TFRecord file."""
    tfrecord_path = str(tmp_path / "test_ranking.tfrecord")
    
    # Create dummy example
    feature = {
        'user_embedding': tf.train.Feature(float_list=tf.train.FloatList(value=[0.1]*384)),
        'item_embedding': tf.train.Feature(float_list=tf.train.FloatList(value=[0.2]*384)),
        'click_label': tf.train.Feature(float_list=tf.train.FloatList(value=[1.0])),
        'read_label': tf.train.Feature(float_list=tf.train.FloatList(value=[0.0])),
        'share_label': tf.train.Feature(float_list=tf.train.FloatList(value=[0.0])),
        'age': tf.train.Feature(int64_list=tf.train.Int64List(value=[25])),
        'gender': tf.train.Feature(bytes_list=tf.train.BytesList(value=[b"male"])),
        'region': tf.train.Feature(bytes_list=tf.train.BytesList(value=[b"US"])),
        'visits': tf.train.Feature(int64_list=tf.train.Int64List(value=[10])),
        'pref_cat': tf.train.Feature(bytes_list=tf.train.BytesList(value=[b"Tech"])),
        'subscription': tf.train.Feature(bytes_list=tf.train.BytesList(value=[b"free"])),
        'device': tf.train.Feature(bytes_list=tf.train.BytesList(value=[b"phone"])),
        'history': tf.train.Feature(bytes_list=tf.train.BytesList(value=[b"i1"]*10)),
        'category': tf.train.Feature(bytes_list=tf.train.BytesList(value=[b"Tech"])),
        'lang': tf.train.Feature(bytes_list=tf.train.BytesList(value=[b"en"])),
        'publish_date': tf.train.Feature(int64_list=tf.train.Int64List(value=[123456789])),
        'action_time': tf.train.Feature(int64_list=tf.train.Int64List(value=[123456790])),
        'user_id': tf.train.Feature(bytes_list=tf.train.BytesList(value=[b"u1"])),
        'item_id': tf.train.Feature(bytes_list=tf.train.BytesList(value=[b"i1"])),
        'title': tf.train.Feature(bytes_list=tf.train.BytesList(value=[b"Title"]))
    }
    example = tf.train.Example(features=tf.train.Features(feature=feature))
    
    with tf.io.TFRecordWriter(tfrecord_path) as writer:
        writer.write(example.SerializeToString())
        
    ds = build_ranking_dataset_from_tfrecords(tfrecord_path, batch_size=1)
    for features, labels in ds.take(1):
        assert "user_embedding" in features
        assert "click_label" in labels
        assert "user_id" not in features # Popped in _parse_ranking_fn
        assert labels["click_label"].numpy()[0] == 1.0

def test_build_retrieval_dataset_from_tfrecords(tmp_path):
    """Test retrieval dataset loader with a dummy TFRecord file."""
    tfrecord_path = str(tmp_path / "test_retrieval.tfrecord")
    
    feature = {
        'user_id': tf.train.Feature(bytes_list=tf.train.BytesList(value=[b"u1"])),
        'item_id': tf.train.Feature(bytes_list=tf.train.BytesList(value=[b"i1"])),
        'age': tf.train.Feature(int64_list=tf.train.Int64List(value=[25])),
        'gender': tf.train.Feature(bytes_list=tf.train.BytesList(value=[b"m"])),
        'region': tf.train.Feature(bytes_list=tf.train.BytesList(value=[b"US"])),
        'visits': tf.train.Feature(int64_list=tf.train.Int64List(value=[5])),
        'pref_cat': tf.train.Feature(bytes_list=tf.train.BytesList(value=[b"T"])),
        'subscription': tf.train.Feature(bytes_list=tf.train.BytesList(value=[b"f"])),
        'device': tf.train.Feature(bytes_list=tf.train.BytesList(value=[b"p"])),
        'user_embedding': tf.train.Feature(float_list=tf.train.FloatList(value=[0.1]*384)),
        'history': tf.train.Feature(bytes_list=tf.train.BytesList(value=[b""]*10)),
        'action_time': tf.train.Feature(int64_list=tf.train.Int64List(value=[0])),
        'category': tf.train.Feature(bytes_list=tf.train.BytesList(value=[b"C"])),
        'title': tf.train.Feature(bytes_list=tf.train.BytesList(value=[b"T"])),
        'lang': tf.train.Feature(bytes_list=tf.train.BytesList(value=[b"e"])),
        'publish_date': tf.train.Feature(int64_list=tf.train.Int64List(value=[0])),
        'item_embedding': tf.train.Feature(float_list=tf.train.FloatList(value=[0.1]*384))
    }
    example = tf.train.Example(features=tf.train.Features(feature=feature))
    
    with tf.io.TFRecordWriter(tfrecord_path) as writer:
        writer.write(example.SerializeToString())
        
    ds = build_retrieval_dataset_from_tfrecords(tfrecord_path, batch_size=1)
    for features, label in ds.take(1):
        assert "age" in features
        assert label.numpy()[0] == b"i1"

@pytest.mark.integration
def test_build_ranking_dataset_in_memory(seed_data):
    """Test the in-memory ranking dataset builder (covers pandas-heavy logic)."""
    # This requires DB seeded data
    ds = build_ranking_dataset(negatives_per_positive=1, batch_size=1)
    assert isinstance(ds, tf.data.Dataset)
    for features, labels in ds.take(1):
        assert "click_label" in labels
