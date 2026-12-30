package com.example.orders.model;

import java.math.BigDecimal;

public class Order {

    private Long id;
    private final Long customerId;
    private final String customerName;
    private final BigDecimal total;
    private OrderStatus status;

    public Order(Long customerId, String customerName, BigDecimal total) {
        this.customerId = customerId;
        this.customerName = customerName;
        this.total = total;
        this.status = OrderStatus.NEW;
    }

    public Long getId() {
        return id;
    }

    public void setId(Long id) {
        this.id = id;
    }

    public Long getCustomerId() {
        return customerId;
    }

    public String getCustomerName() {
        return customerName;
    }

    public BigDecimal getTotal() {
        return total;
    }

    public OrderStatus getStatus() {
        return status;
    }

    public void setStatus(OrderStatus status) {
        this.status = status;
    }
}
