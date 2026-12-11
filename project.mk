#PROJECT_DEPS := hcDnn hcBlas
PROJECT_DEPS :=

hcPytorch:PRIVATE_BUILD_DIR :=$(TARGET_BUILD_DIR)/framework/hcPytorch
hcPytorch:PRIVATE_MK_FILE := $(abspath $(lastword $(MAKEFILE_LIST)))
hcPytorch:PRIVATE_MK_PATH := $(patsubst %/, %, $(dir $(PRIVATE_MK_FILE)))
hcPytorch:PRIVATE_PYTORCH_HPCC_COMPILER_PATH := $(if $(HPCC_CLANG_PATH),$(HPCC_CLANG_PATH),"")
hcPytorch:PYTHON_VERSION ?= 3.8.16
hcPytorch: $(PROJECT_DEPS)
	echo "DEFAULT_INSTALL_DIR: "$(DEFAULT_INSTALL_DIR)
	echo "TARGET_BUILD_DIR: "$(TARGET_BUILD_DIR)
	echo "PRIVATE_BUILD_DIR: "$(PRIVATE_BUILD_DIR)
	echo "PRIVATE_MK_PATH: "$(PRIVATE_MK_PATH)
	echo "HPCC_CLANG_PATH: "$(HPCC_CLANG_PATH)
	echo "BUILD_TYPE: "$(BUILD_TYPE)
	echo "PRIVATE_PYTORCH_HPCC_COMPILER_PATH: "$(PRIVATE_PYTORCH_HPCC_COMPILER_PATH)
	echo "HPCC_VERSION: "$(HPCC_VERSION)
	echo "NUM_JOB: "$(NUM_JOB)
	echo "PYTHON_VERSION: "$(PYTHON_VERSION)

	mkdir -p $(DEFAULT_INSTALL_DIR)/wheel/

	bash $(PRIVATE_MK_PATH)/hpcc_tools/build_and_run.sh        \
		--hpcc_path $(DEFAULT_INSTALL_DIR)                               \
		--hpcc_compiler_path $(PRIVATE_PYTORCH_HPCC_COMPILER_PATH)       \
		--conda_env_dst_python_version $(PYTHON_VERSION)                 \
		--py_setup_cmd bdist_wheel                                       \
		--remove_cache                                                   \
		--clean_conda_env_dst                                            \
		--build_type "$(BUILD_TYPE)"                                     \
		--hpcc_version "$(HPCC_VERSION)"                                 \
		--max_jobs "$(NUM_JOB)"                                         \
		--dst_wheel_dir_path $(DEFAULT_INSTALL_DIR)/wheel/               \
		--verbose

	mkdir -p $(DEFAULT_INSTALL_DIR)/test/acl/bin/pytorch/
	cp $(PRIVATE_MK_PATH)/build/bin/* $(DEFAULT_INSTALL_DIR)/test/acl/bin/pytorch/
	cp -rf $(PRIVATE_MK_PATH)/hpcc_tests $(DEFAULT_INSTALL_DIR)/test/acl/bin/pytorch/
	cp -rf $(PRIVATE_MK_PATH)/hpcc_samples $(DEFAULT_INSTALL_DIR)/test/acl/bin/pytorch/
	cp -rf $(PRIVATE_MK_PATH)/test $(DEFAULT_INSTALL_DIR)/test/acl/bin/pytorch/
	cp -rf $(PRIVATE_MK_PATH)/tools $(DEFAULT_INSTALL_DIR)/test/acl/bin/pytorch/


hcPytorch-clean:PRIVATE_BUILD_DIR :=$(TARGET_BUILD_DIR)/framework/hcPytorch
hcPytorch-clean:PRIVATE_MK_FILE := $(abspath $(lastword $(MAKEFILE_LIST)))
hcPytorch-clean:PRIVATE_MK_PATH := $(patsubst %/, %, $(dir $(PRIVATE_MK_FILE)))
hcPytorch-clean:
	bash $(PRIVATE_MK_PATH)/hpcc_tools/build_and_run.sh        \
		--hpcc_path $(DEFAULT_INSTALL_DIR)                               \
		--remove_cache                                                   \
		--skip_build                                                     \
		--verbose
