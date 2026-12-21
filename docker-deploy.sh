#!/bin/bash

# EchoMind 智能客服系统 - Docker 部署脚本


set -eo pipefail
cd -- "$(dirname -- "$0")"

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 配置
ENV_FILE=${ECHOMIND_ENV_FILE:-.env.example}

compose() {
    docker compose --env-file "$ENV_FILE" "$@"
}

# 函数：打印信息
print_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

print_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# 函数：检查依赖
check_dependencies() {
    print_info "检查依赖..."

    if ! command -v docker &> /dev/null; then
        print_error "Docker 未安装，请先安装 Docker"
        exit 1
    fi

    if ! docker compose version >/dev/null 2>&1; then
        print_error "Docker Compose 未安装，请先安装 Docker Compose"
        exit 1
    fi

    print_info "依赖检查完成"
}

check_env_file() {
    [[ -f "$ENV_FILE" ]] || { print_error "找不到配置文件 $ENV_FILE"; return 1; }
    compose config --quiet
}

# 函数：构建镜像
build_images() {
    print_info "构建 Docker 镜像..."

    compose build

    print_info "镜像构建完成"
}

# 函数：启动服务
start_services() {
    print_info "启动服务..."

    compose up -d --wait

    print_info "服务启动完成"
}

# 函数：停止服务
stop_services() {
    print_info "停止服务..."

    compose down

    print_info "服务已停止"
}

# 函数：重启服务
restart_services() {
    print_info "重启服务..."

    compose restart

    print_info "服务已重启"
}

# 函数：查看服务状态
status_services() {
    print_info "服务状态:"

    compose ps
}

# 函数：查看日志
view_logs() {
    local service=$1

    if [ -z "$service" ]; then
        print_info "查看所有服务日志..."
        compose logs -f
    else
        print_info "查看 $service 服务日志..."
        compose logs -f "$service"
    fi
}

# 函数：健康检查
health_check() {
    compose exec -T echomind curl -fsS http://localhost:8000/ready
    compose exec -T redis sh -c 'if [ -n "$REDIS_PASSWORD" ]; then REDISCLI_AUTH="$REDIS_PASSWORD" redis-cli ping; else redis-cli ping; fi' | grep -q PONG
    compose exec -T chromadb curl -fsS http://localhost:8000/api/v1/heartbeat
    compose exec -T prometheus wget -qO- http://127.0.0.1:9090/-/healthy
    compose exec -T nginx wget -qO- http://127.0.0.1/health
}

# 函数：清理资源
cleanup() {
    print_warn "清理所有资源（包括数据卷）..."

    read -p "确认清理？这将删除所有数据 (y/N): " -n 1 -r
    echo

    if [[ $REPLY =~ ^[Yy]$ ]]; then
        compose down -v
        print_info "清理完成"
    else
        print_info "清理已取消"
    fi
}

# Cold volume snapshots. Never copy a running database file.
volume_tar() {
    local service=$1 directory=$2
    shift 2
    compose run --rm -T --no-deps --user 0 --entrypoint tar "$service" -C "$directory" "$@"
}

backup_data() {
    umask 077
    local destination="backups/$(date +%Y%m%d_%H%M%S)"
    health_check
    mkdir -p backups
    mkdir "$destination"
    trap 'compose start redis chromadb echomind' EXIT
    compose stop echomind
    compose stop redis chromadb
    volume_tar redis /data -cf - . > "$destination/redis.tar"
    volume_tar chromadb /chroma/chroma -cf - . > "$destination/chroma.tar"
    volume_tar echomind /app/data -cf - . > "$destination/appdata.tar"
    compose start redis chromadb echomind
    trap - EXIT
    touch "$destination/complete"
    print_info "备份完成 $destination"
}

restore_data() {
    local source=$1
    [[ -n "$source" && -f "$source/complete" ]] || { print_error "请指定完整的备份目录"; return 1; }
    # Restore into a separate project. Never overlay live AOF segments or SQLite journals.
    [[ -n "${COMPOSE_PROJECT_NAME:-}" && -z "$(compose ps -aq)" ]] || {
        print_error "请为恢复指定全新的 COMPOSE_PROJECT_NAME"
        return 1
    }
    for file in redis chroma appdata; do tar -tf "$source/$file.tar" >/dev/null; done
    for volume in redis-data chromadb-data runtime-data; do
        if docker volume inspect "${COMPOSE_PROJECT_NAME}_$volume" >/dev/null 2>&1; then
            print_error "目标卷已经存在，请改用空项目"
            return 1
        fi
    done
    read -r -p "确认把备份恢复到新项目 $COMPOSE_PROJECT_NAME (y/N)？" answer
    [[ "$answer" =~ ^[Yy]$ ]] || return 0
    compose build echomind
    volume_tar redis /data -xf - < "$source/redis.tar"
    volume_tar chromadb /chroma/chroma -xf - < "$source/chroma.tar"
    volume_tar echomind /app/data -xf - < "$source/appdata.tar"
    print_info "恢复完成。请为新项目选择空闲端口后执行 start"
}

# 函数：显示帮助信息
show_help() {
    cat << EOF
EchoMind 智能客服系统 - Docker 部署脚本

用法: ./docker-deploy.sh [命令]

命令:
    install     初始化安装（检查依赖和配置、构建镜像）
    start       启动所有服务
    stop        停止所有服务
    restart     重启所有服务
    status      查看服务状态
    logs        查看服务日志（可选指定服务名）
    health      执行健康检查
    build       重新构建镜像
    cleanup     清理所有资源（包括数据）
    backup      备份数据
    restore     恢复数据（需指定备份目录）
    help        显示此帮助信息

示例:
    ./docker-deploy.sh install
    ./docker-deploy.sh start
    ./docker-deploy.sh logs echomind
    ./docker-deploy.sh backup
    COMPOSE_PROJECT_NAME=restored ./docker-deploy.sh restore backups/20231201_120000

环境变量:
    默认使用 .env.example。设置 ECHOMIND_ENV_FILE 可切换配置。
    恢复只允许使用全新的 COMPOSE_PROJECT_NAME。

EOF
}

# 主函数
main() {
    case "${1:-help}" in
        install)
            check_dependencies
            check_env_file
            build_images
            print_info "安装完成！运行 './docker-deploy.sh start' 启动服务"
            ;;
        start)
            check_env_file
            start_services
            health_check
            ;;
        stop)
            stop_services
            ;;
        restart)
            restart_services
            ;;
        status)
            status_services
            ;;
        logs)
            view_logs "$2"
            ;;
        health)
            health_check
            ;;
        build)
            build_images
            ;;
        cleanup)
            cleanup
            ;;
        backup)
            backup_data
            ;;
        restore)
            restore_data "$2"
            ;;
        help|--help|-h)
            show_help
            ;;
        *)
            print_error "未知命令: $1"
            show_help
            exit 1
            ;;
    esac
}

# 执行主函数
main "$@"
