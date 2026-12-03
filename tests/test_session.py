"""fea.mesh.session - gmsh_session, GmshError, gmsh_version."""

from __future__ import annotations

import threading

import gmsh
import pytest

from fea.mesh.session import GmshError, gmsh_session, gmsh_version


def test_initializes_and_finalizes():
    assert not gmsh.isInitialized()
    with gmsh_session() as g:
        assert g is gmsh
        assert gmsh.isInitialized()
        gmsh.model.add("m")  # API usable
    assert not gmsh.isInitialized()


def test_nested_reuse_does_not_finalize_outer():
    with gmsh_session():
        gmsh.model.add("outer_model")
        with gmsh_session() as inner:
            assert inner is gmsh
            assert gmsh.isInitialized()
        assert gmsh.isInitialized(), "inner session must not finalize the outer one"
        assert gmsh.model.getCurrent() == "outer_model"
    assert not gmsh.isInitialized()


def test_finalizes_on_exception():
    with pytest.raises(ZeroDivisionError):
        with gmsh_session():
            1 / 0  # noqa: B018
    assert not gmsh.isInitialized()


def test_inner_exception_keeps_outer_alive():
    with gmsh_session():
        with pytest.raises(KeyError):
            with gmsh_session():
                raise KeyError("x")
        assert gmsh.isInitialized()
    assert not gmsh.isInitialized()


@pytest.mark.parametrize("verbose,expected", [(False, 0), (True, 1)])
def test_verbose_toggles_terminal(verbose, expected):
    with gmsh_session(verbose=verbose):
        assert gmsh.option.getNumber("General.Terminal") == expected


def test_default_is_quiet():
    with gmsh_session():
        assert gmsh.option.getNumber("General.Terminal") == 0


def test_nested_restores_terminal_value():
    with gmsh_session(verbose=False):
        with gmsh_session(verbose=True):
            assert gmsh.option.getNumber("General.Terminal") == 1
        assert gmsh.option.getNumber("General.Terminal") == 0
        with gmsh_session(verbose=False):
            assert gmsh.option.getNumber("General.Terminal") == 0
    with gmsh_session(verbose=True):
        with gmsh_session(verbose=False):
            assert gmsh.option.getNumber("General.Terminal") == 0
        assert gmsh.option.getNumber("General.Terminal") == 1


def test_reuses_user_initialized_session(gmsh_raw):
    gmsh_raw.model.add("user_model")
    gmsh_raw.option.setNumber("General.Terminal", 0)
    with gmsh_session(verbose=True):
        assert gmsh.option.getNumber("General.Terminal") == 1
    assert gmsh.isInitialized()
    assert gmsh.model.getCurrent() == "user_model"
    assert gmsh.option.getNumber("General.Terminal") == 0


def test_num_threads():
    with gmsh_session(num_threads=2):
        assert gmsh.option.getNumber("General.NumThreads") == 2


def test_usable_from_worker_thread():
    """interruptible=True is only legal in the main thread; the session must handle threads."""
    errors: list[BaseException] = []

    def work():
        try:
            with gmsh_session():
                gmsh.model.add("threaded")
                gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)
                gmsh.model.occ.synchronize()
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    t = threading.Thread(target=work)
    t.start()
    t.join(60)
    assert not t.is_alive()
    assert not errors, errors
    assert not gmsh.isInitialized()


def test_gmsh_version():
    v = gmsh_version()
    assert isinstance(v, str)
    assert v == gmsh.__version__
    assert v.count(".") >= 1
    assert not gmsh.isInitialized()


def test_gmsh_error_is_runtime_error():
    assert issubclass(GmshError, RuntimeError)
    err = GmshError("boom")
    assert "boom" in str(err)
