def test_packages_importable():
    import ballbeam
    import ballbeam.model
    import ballbeam.control
    import ballbeam.sim
    import ballbeam.scenarios
    import ballbeam.viz
    assert ballbeam.__version__ == "0.1.0"
