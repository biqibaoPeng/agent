#!/bin/bash

# EchoMind 镜像运行脚本
# 提供多种运行配置选项

set -eo pipefail
cd -- "$(dirname -- "$0")"

# 配置
IMAGE_NAME="echomind"
CONTAINER_NAME="echomind-app"
VERSION=${VERSION:-latest}
REGISTRY=""  # 如果镜像在私有仓库，设置为 registry.example.com/

# 默认端口映射
API_PORT=8000

# 默认卷映射
DATA_DIR="./data"
LOGS_DIR="./logs"
CONFIG_DIR="./config"

# 颜色定义
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
RED='\033[0;31m'
NC='\033[0m'

print_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

show_help() {
    cat << EOF
EchoMind Docker 镜像运行工具

用法: ./run-image.sh [命令] [选项]

命令:
    run             运行容器（默认模式）
    run-dev         运行开发模式容器
    run-test        运行测试容器
    stop            停止容器
    restart         重启容器
    logs            查看容器日志
    shell           进入容器 shell
    status          查看容器状态
    clean           清理指定容器，保留挂载数据
    help            显示此帮助

选项:
    --detach        后台运行
    --ports         自定义端口映射
    --env-file      指定环境变量文件
    --volume        自定义卷映射
    --name          自定义容器名称
    --network       自定义网络
    --restart       指定重启策略

示例:
    ./run-image.sh run
    ./run-image.sh run-dev --detach
    ./run-image.sh run --env-file .env.prod
    ./run-image.sh logs
    ./run-image.sh shell

生产环境运行:
    ./run-image.sh run \\
        --env-file .env.prod \\
        --detach \\
        --restart unless-stopped

开发环境运行:
    ./run-image.sh run-dev \\
        --volume "$PWD/api:/app/api" \\
        --detach

EOF
}

# 创建必要的目录
ensure_directories() {
    mkdir -p "$DATA_DIR"
    mkdir -p "$LOGS_DIR"
    mkdir -p "$CONFIG_DIR"
}

# 运行容器
run_container() {
    local mode=$1
    shift || true

    local detach=false
    local env_file=""
    local network=""
    local custom_ports=""
    local -a custom_volumes=()
    local container_name="$CONTAINER_NAME"
    local restart_policy="no"

    # 解析参数
    while [[ $# -gt 0 ]]; do
        case $1 in
            --detach|-d)
                detach=true
                shift
                ;;
            --env-file)
                env_file="$2"
                shift 2
                ;;
            --ports|-p)
                custom_ports="$2"
                shift 2
                ;;
            --volume|-v)
                custom_volumes+=(-v "$2")
                shift 2
                ;;
            --name)
                container_name="$2"
                shift 2
                ;;
            --network)
                network="$2"
                shift 2
                ;;
            --restart)
                restart_policy="$2"
                shift 2
                ;;
            *)
                print_error "未知参数 $1"
                return 2
                ;;
        esac
    done

    case "$mode" in
        test) IMAGE_NAME=echomind-test ;;
        dev) IMAGE_NAME=echomind-dev ;;
    esac
    local image_tag="${REGISTRY}${IMAGE_NAME}:${VERSION}"
    local -a args=(docker run)
    if [[ -n $network ]]; then args+=(--network "$network"); fi
    if [[ -n $env_file ]]; then args+=(--env-file "$env_file"); fi
    if [[ $mode == test ]]; then
        "${args[@]}" --rm -e ECHOMIND_MODE=demo "$image_tag"
        return
    fi
    ensure_directories
    args+=(--name "$container_name")
    if [[ $detach == true ]]; then args+=(-d); fi
    if [[ $mode == prod && $restart_policy == no ]]; then restart_policy=unless-stopped; fi
    args+=(--restart "$restart_policy" -p "${custom_ports:-127.0.0.1:$API_PORT:8000}")
    args+=(-v "$PWD/data:/app/data" -v "$PWD/logs:/app/logs" -v "$PWD/config:/app/config:ro")
    "${args[@]}" "${custom_volumes[@]}" "$image_tag"
    if [[ $detach == true ]]; then print_info "容器已启动 $container_name"; fi
}

# 停止容器
stop_container() {
    local name=${1:-$CONTAINER_NAME}

    print_info "停止容器: $name"

    if docker ps --format '{{.Names}}' | grep -Fxq -- "$name"; then
        docker stop "$name"
        print_info "✓ 容器已停止"
    else
        print_warn "容器 $name 未运行"
    fi
}

# 重启容器
restart_container() {
    local name=${1:-$CONTAINER_NAME}

    print_info "重启容器: $name"

    if docker ps -a --format '{{.Names}}' | grep -Fxq -- "$name"; then
        docker restart "$name"
        print_info "✓ 容器已重启"
    else
        print_error "容器 $name 不存在"
        exit 1
    fi
}

# 查看日志
view_logs() {
    local name=${1:-$CONTAINER_NAME}
    local follow=${2:-true}

    if [ "$follow" = "true" ]; then
        docker logs -f "$name"
    else
        docker logs "$name"
    fi
}

# 进入容器 shell
enter_shell() {
    local name=${1:-$CONTAINER_NAME}

    print_info "进入容器 shell: $name"

    if docker ps --format '{{.Names}}' | grep -Fxq -- "$name"; then
        docker exec -it "$name" /bin/bash
    else
        print_error "容器 $name 未运行"
        exit 1
    fi
}

# 查看状态
show_status() {
    local name=${1:-$CONTAINER_NAME}

    print_info "容器状态: $name"

    if docker ps -a --format '{{.Names}}' | grep -Fxq -- "$name"; then
        docker ps -a --filter "name=$name" --format "table {{.Names}}\t{{.Status}}\t{{.Ports}}"
    else
        print_warn "容器 $name 不存在"
    fi
}

# 清理容器
clean_container() {
    local name=${1:-$CONTAINER_NAME}

    print_warn "清理容器 $name，保留挂载数据"

    read -p "确认删除这个容器？ (y/N): " -n 1 -r
    echo

    if [[ $REPLY =~ ^[Yy]$ ]]; then
        docker stop "$name" 2>/dev/null || true
        docker rm "$name" 2>/dev/null || true
        print_info "✓ 容器已清理"
    else
        print_info "清理已取消"
    fi
}

# 主函数
main() {
    local command=${1:-run}
    shift || true

    case $command in
        run)
            run_container "" "$@"
            ;;
        run-dev)
            run_container "dev" "$@"
            ;;
        run-test)
            run_container "test" "$@"
            ;;
        run-prod)
            run_container "prod" "$@"
            ;;
        stop)
            stop_container "$1"
            ;;
        restart)
            restart_container "$1"
            ;;
        logs)
            if [ "$1" = "--no-follow" ]; then
                view_logs "$2" "false"
            else
                view_logs "$1" "true"
            fi
            ;;
        shell)
            enter_shell "$1"
            ;;
        status)
            show_status "$1"
            ;;
        clean)
            clean_container "$1"
            ;;
        help|--help|-h)
            show_help
            ;;
        *)
            print_error "未知命令: $command"
            show_help
            exit 1
            ;;
    esac
}

# 执行主函数
main "$@"
